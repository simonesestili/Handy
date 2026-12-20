//! Optional, read-only companion to hooks/transcription. One child per
//! dictation, JSON lines on stdin. It cannot change or delay the paste.
use crate::tray::TrayIconState;
use serde::Serialize;
use std::path::Path;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::AppHandle;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio::time::timeout;

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Started {
        session: u64,
    },
    Ready,
    Partial {
        committed: String,
        tentative: String,
    },
    Transcribing,
    Cancelled,
    Finished,
}

// The recording owns the only strong sender. Captured callbacks never
// accidentally target a subsequent recording or keep the old pipe open.
static CURRENT: Mutex<Option<mpsc::Sender<Event>>> = Mutex::new(None);

pub fn current() -> Option<mpsc::WeakSender<Event>> {
    CURRENT
        .lock()
        .unwrap()
        .as_ref()
        .map(mpsc::Sender::downgrade)
}

pub fn state(app: &AppHandle, state: TrayIconState) {
    match state {
        TrayIconState::Recording => {
            let Some(path) = crate::portable::app_data_dir(app)
                .ok()
                .map(|dir| dir.join("hooks/live-transcription"))
                .filter(|path| path.is_file())
            else {
                return;
            };
            let session = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            let (tx, rx) = mpsc::channel(8);
            *CURRENT.lock().unwrap() = Some(tx);
            tauri::async_runtime::spawn(async move {
                if run(&path, session, rx).await.is_err() {
                    log::warn!("Live transcription hook unavailable");
                }
            });
        }
        TrayIconState::Transcribing => {
            if let Some(tx) = CURRENT.lock().unwrap().as_ref() {
                let _ = tx.try_send(Event::Transcribing);
            }
        }
        TrayIconState::Idle => finish(Event::Finished),
    }
}

pub fn finish(event: Event) {
    if let Some(tx) = CURRENT.lock().unwrap().take() {
        let _ = tx.try_send(event);
    }
}

pub fn partial(hook: &Option<mpsc::WeakSender<Event>>, committed: &str, tentative: &str) {
    if let Some(tx) = hook.as_ref().and_then(mpsc::WeakSender::upgrade) {
        // Never queue unlimited text behind a slow reader. Leave room for
        // readiness, processing and dismissal even if the reader stalls.
        if tx.capacity() > 3 {
            let _ = tx.try_send(Event::Partial {
                committed: committed.to_owned(),
                tentative: tentative.to_owned(),
            });
        }
    }
}

async fn run(path: &Path, session: u64, mut rx: mpsc::Receiver<Event>) -> anyhow::Result<()> {
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let mut next = Some(Event::Started { session });
    while let Some(event) = next {
        let mut line = serde_json::to_vec(&event)?;
        line.push(b'\n');
        timeout(Duration::from_secs(2), stdin.write_all(&line)).await??;
        if matches!(event, Event::Cancelled | Event::Finished) {
            break;
        }
        next = rx.recv().await;
    }
    drop(stdin);
    let status = timeout(Duration::from_secs(2), child.wait()).await??;
    anyhow::ensure!(status.success(), "live hook exited unsuccessfully");
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn partial_backpressure_leaves_room_for_lifecycle_events() {
        let (tx, mut rx) = mpsc::channel(8);
        let hook = Some(tx.downgrade());
        for _ in 0..100 {
            partial(&hook, "hello", "world");
        }
        tx.try_send(Event::Ready).unwrap();
        tx.try_send(Event::Transcribing).unwrap();
        tx.try_send(Event::Finished).unwrap();
        drop(tx);
        partial(&hook, "late", "text");
        for _ in 0..5 {
            assert!(matches!(rx.try_recv(), Ok(Event::Partial { .. })));
        }
        assert!(matches!(rx.try_recv(), Ok(Event::Ready)));
        assert!(matches!(rx.try_recv(), Ok(Event::Transcribing)));
        assert!(matches!(rx.try_recv(), Ok(Event::Finished)));
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[tokio::test]
    async fn one_pipe_per_recording_escapes_text_and_closes_on_cancel() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("live-transcription");
        std::fs::write(&path, "#!/bin/sh\ncat > \"$0.events\"\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (tx, rx) = mpsc::channel(8);
        tx.try_send(Event::Ready).unwrap();
        partial(&Some(tx.downgrade()), "hello\nworld", "é");
        tx.try_send(Event::Cancelled).unwrap();
        run(&path, 7, rx).await.unwrap();
        let data = std::fs::read_to_string(path.with_extension("events")).unwrap();
        let lines: Vec<serde_json::Value> = data
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(
            lines[0],
            serde_json::json!({"event":"started", "session":7})
        );
        assert_eq!(lines[1]["event"], "ready");
        assert_eq!(
            lines[2],
            serde_json::json!({"event":"partial", "committed":"hello\nworld", "tentative":"é"})
        );
        assert_eq!(lines[3]["event"], "cancelled");
    }

    #[tokio::test]
    async fn hung_child_is_reaped_on_eof() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("live-transcription");
        std::fs::write(&path, "#!/bin/sh\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (tx, rx) = mpsc::channel(8);
        drop(tx);
        assert!(timeout(Duration::from_secs(5), run(&path, 7, rx))
            .await
            .unwrap()
            .is_err());
    }
}
