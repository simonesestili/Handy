//! A recording's live decode: a stream the model decodes as audio arrives,
//! or long-form chunks decoded as the recording goes.

use std::iter::Peekable;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use log::{debug, error, info};
use transcribe_cpp::StreamOptions;

use super::chunked::{ChunkSetup, ChunkedDecode, PendingSetup};
use super::policy::LiveDecode;
use super::{
    emit_stream_text, join_chunks, lock_perf, PreviewScript, RunOutcome, RunSetup, StreamCmd,
    StreamFinalizeReply, StreamPerf, TranscriptionManager,
};
use crate::audio_toolkit::OutputLanguageEvidence;
use crate::engine_supervisor::{EngineError, LoadedInfo, StreamHandle, StreamProgress};
use crate::settings::{get_settings, AppSettings};

/// One recording's live decode.
pub(super) struct LiveSession<'a> {
    decoder: LiveDecoder<'a>,
}

enum LiveDecoder<'a> {
    /// With the run setup its result finishes with.
    Stream(StreamSession<'a>, Box<RunSetup>),
    /// Its setup is resolved by its first chunk.
    Chunked(Box<ChunkedDecode<'a>>),
}

/// A decoded text and the language the model detected in it, if any.
type Decoded = (String, Option<String>);

// Only take audio frames. Leave Finalize (including its reply channel) or
// Cancel in the same queue, even when the recording ends between drafts.
fn preview_opening(
    commands: &mut Peekable<impl Iterator<Item = StreamCmd>>,
    cancelled: &AtomicBool,
    mut draft: impl FnMut(&[f32]) -> bool,
) -> Option<Vec<f32>> {
    const HALF_SECOND: usize = 8_000; // 16 kHz mono
    let mut audio = Vec::new();
    let mut next = HALF_SECOND;
    while let Some(StreamCmd::Feed(frame)) = commands.peek() {
        if cancelled.load(Ordering::Acquire) {
            return None;
        }
        audio.extend_from_slice(frame);
        commands.next();
        if audio.len() >= next {
            // A late first frame can already contain the whole opening.
            if audio.len() >= 4 * HALF_SECOND || !draft(&audio) || next == 3 * HALF_SECOND {
                break;
            }
            next += HALF_SECOND;
        }
    }
    (!cancelled.load(Ordering::Acquire)).then_some(audio)
}

impl<'a> LiveSession<'a> {
    /// Begins the live decode `mode` picks on the loaded model. `None` when
    /// there is none or it couldn't begin: the recording is then transcribed
    /// in batch when it stops.
    pub(super) fn begin(
        tm: &'a TranscriptionManager,
        mode: LiveDecode,
        info: &LoadedInfo,
        model_id: &str,
        commands: &mut Peekable<impl Iterator<Item = StreamCmd>>,
        cancelled: &AtomicBool,
    ) -> Option<Self> {
        if mode == LiveDecode::None {
            return None;
        }
        // The same run setup as the batch path: task + language gated
        // against what the model actually advertises.
        let settings = get_settings(&tm.app_handle);
        let plan = tm.language_plan(&settings, model_id, info);
        let decoder = match mode {
            LiveDecode::None => unreachable!("returned above"),
            LiveDecode::Stream => {
                // A stream's language is fixed before any audio, so it can't
                // be detected; a detect plan falls back.
                let setup = tm.setup_for(info, &settings, &plan, &[]);
                // Unified English's first native update needs 1040 ms of speech
                // and 1040 ms of lookahead. Use the already-loaded model for a
                // few tentative snapshots. Replay every sample to the ordinary
                // stream so the preview never changes which words get pasted.
                let hook = crate::live_transcription_hook::current();
                let mut opening = Vec::new();
                if hook.is_some() && info.arch == "parakeet" && info.variant == "unified-en-0.6b" {
                    let mark = tm.engine.cancel_mark();
                    tm.stream_active.store(true, Ordering::Release);
                    opening = preview_opening(commands, cancelled, |audio| {
                        if !tm.router.is_open() {
                            return false;
                        }
                        let Ok(draft) =
                            tm.run_batch(mark, audio.to_vec(), &setup.run_options, model_id)
                        else {
                            return false;
                        };
                        if !draft.text.trim().is_empty() {
                            crate::live_transcription_hook::partial(&hook, "", &draft.text);
                        }
                        true
                    })?;
                }
                let mut stream = StreamSession::begin(tm, info, &settings, &setup, model_id)?;
                if !opening.is_empty() {
                    stream.feed(opening);
                }
                LiveDecoder::Stream(stream, Box::new(setup))
            }
            LiveDecode::Chunked => {
                info!("Live long-form chunking started (model '{}')", model_id);
                let backend = settings.vad_backend;
                LiveDecoder::Chunked(Box::new(ChunkedDecode::new(
                    tm,
                    tm.engine.cancel_mark(),
                    ChunkSetup::Pending(Box::new(PendingSetup {
                        plan,
                        info: info.clone(),
                        settings,
                    })),
                    model_id,
                    backend,
                )))
            }
        };
        Some(Self { decoder })
    }

    pub(super) fn feed(&mut self, pcm: Vec<f32>) {
        match &mut self.decoder {
            LiveDecoder::Stream(stream, _) => stream.feed(pcm),
            LiveDecoder::Chunked(chunks) => chunks.push(pcm),
        }
    }

    /// The live result; `None` to transcribe the recording in batch instead.
    /// `recorded_samples` is the whole recording's length.
    pub(super) fn finish(self, recorded_samples: usize) -> StreamFinalizeReply {
        match self.decoder {
            LiveDecoder::Stream(stream, setup) => {
                Ok(stream
                    .finish()?
                    .map(|(text, model_detected_language)| RunOutcome {
                        setup: *setup,
                        text,
                        model_detected_language,
                    }))
            }
            LiveDecoder::Chunked(chunks) => finish_chunks(*chunks, recorded_samples),
        }
    }
}

fn finish_chunks(
    chunks: ChunkedDecode<'_>,
    recorded_samples: usize,
) -> Result<Option<RunOutcome>, EngineError> {
    // A failure stops the decode short of the recording; report the failure.
    if chunks.samples() != recorded_samples && !chunks.failed() {
        debug!(
            "Live chunks saw {} of the recording's {} samples; transcribing it in batch",
            chunks.samples(),
            recorded_samples
        );
        return Ok(None);
    }
    let while_recording = chunks.decoded();
    match chunks.finish() {
        Ok((transcripts, setup)) => {
            if while_recording > 0 {
                info!(
                    "{} of {} chunks were decoded while recording",
                    while_recording,
                    transcripts.len()
                );
            }
            let (text, model_detected_language) = join_chunks(transcripts);
            Ok(Some(RunOutcome {
                setup,
                text,
                model_detected_language,
            }))
        }
        Err(EngineError::Cancelled) => Err(EngineError::Cancelled),
        Err(e) => {
            info!("Live chunks failed ({}); transcribing in batch", e);
            Ok(None)
        }
    }
}

/// A stream the model decodes as audio arrives, with preview text emitted
/// to the overlay.
struct StreamSession<'a> {
    tm: &'a TranscriptionManager,
    model_id: String,
    stream: StreamHandle,
    perf: Arc<Mutex<StreamPerf>>,
    /// In auto mode the model's own LID is the best remaining evidence; the
    /// snapshot is only materialized when it can change the outcome.
    want_language: bool,
}

impl<'a> StreamSession<'a> {
    fn begin(
        tm: &'a TranscriptionManager,
        info: &LoadedInfo,
        settings: &AppSettings,
        setup: &RunSetup,
        model_id: &str,
    ) -> Option<Self> {
        let output_language = setup.output_language(settings, None);

        // Feed results arrive on the engine's thread; this callback only
        // converts and emits preview text.
        let perf = Arc::new(Mutex::new(StreamPerf::new()));
        let on_progress = {
            let perf = Arc::clone(&perf);
            let app_handle = tm.app_handle.clone();
            let preview_script = PreviewScript::new(settings.chinese_script, &output_language);
            let hook = crate::live_transcription_hook::current();
            move |progress: StreamProgress| {
                let mut perf = lock_perf(&perf);
                perf.record_compute(progress.elapsed);
                perf.record_update(&progress.update);
                if let Some(text) = progress.text {
                    perf.record_emit();
                    let (committed, tentative) =
                        preview_script.convert(&text.committed, &text.tentative);
                    emit_stream_text(&app_handle, &committed, &tentative);
                    crate::live_transcription_hook::partial(&hook, &committed, &tentative);
                }
                perf.maybe_log();
            }
        };

        // Run the stream in the engine's worker process. Feeds are queued
        // without waiting; a crashed or hung worker makes finalize report no
        // result, and the caller falls back to batch transcription.
        // StreamOptions::default() uses CommitPolicy::Auto and lets the
        // family pick its own streaming strategy (no family-specific ext).
        let stream = match tm.engine.start_stream(
            setup.run_options.clone(),
            StreamOptions::default(),
            on_progress,
        ) {
            Ok(stream) => stream,
            Err(e) => {
                error!("Failed to begin stream: {}", e);
                tm.forget_model_if_engine_dropped(model_id, &e.to_string());
                return None;
            }
        };

        tm.stream_active.store(true, Ordering::Release);
        info!(
            "Live streaming transcription started (model '{}', backend '{}')",
            model_id, info.backend
        );
        Some(Self {
            tm,
            model_id: model_id.to_string(),
            stream,
            perf,
            want_language: matches!(output_language, OutputLanguageEvidence::Unknown),
        })
    }

    fn feed(&mut self, pcm: Vec<f32>) {
        lock_perf(&self.perf).record_feed(pcm.len());
        self.stream.feed(pcm);
    }

    fn finish(self) -> Result<Option<Decoded>, EngineError> {
        let result = match self.stream.finalize(self.want_language) {
            // After finalize the committed prefix holds the full text;
            // display() = committed + tentative is the safe read.
            Ok(Some(finalized)) => {
                let mut perf = lock_perf(&self.perf);
                perf.record_compute(finalized.elapsed);
                perf.record_update(&finalized.update);
                if finalized.text.full.trim().is_empty() {
                    // A stream can miss what a run over the whole recording
                    // finds, so empty text retries in batch.
                    info!("Live transcription produced no text; retrying in batch");
                    Ok(None)
                } else {
                    Ok(Some((finalized.text.full, finalized.language)))
                }
            }
            Ok(None) => {
                error!(
                    "Live transcription could not be finalized; \
                     falling back to batch transcription"
                );
                self.tm.forget_model_if_engine_dropped(
                    &self.model_id,
                    "live transcription failed and the model could not be restarted",
                );
                Ok(None)
            }
            Err(e) => {
                info!("Live transcription finalize stopped: {}", e);
                Err(e)
            }
        };
        let chars = match &result {
            Ok(Some((text, _))) => text.len(),
            _ => 0,
        };
        lock_perf(&self.perf).log_finalized(chars);
        result
    }
}

#[cfg(test)]
mod opening_tests {
    use super::*;

    #[test]
    fn drafts_preserve_every_frame_and_the_finalize_handshake() {
        for (count, expected) in [(3, 0), (14, 1), (31, 3), (56, 3)] {
            let (reply, _rx) = std::sync::mpsc::channel();
            let audio: Vec<_> = (0..count * 800).map(|i| i as f32).collect();
            let mut commands = audio
                .chunks(800)
                .map(|x| StreamCmd::Feed(x.to_vec()))
                .chain([StreamCmd::Finalize {
                    reply,
                    samples: audio.len(),
                }])
                .peekable();
            let mut drafts = 0;
            let mut replay = preview_opening(&mut commands, &AtomicBool::new(false), |pcm| {
                drafts += 1;
                assert_eq!(pcm, &audio[..drafts * 8000]);
                true
            })
            .unwrap();
            assert_eq!(drafts, expected);
            while let Some(StreamCmd::Feed(pcm)) = commands.peek() {
                replay.extend_from_slice(pcm);
                commands.next();
            }
            assert_eq!(replay, audio);
            assert!(
                matches!(commands.next(), Some(StreamCmd::Finalize { samples, .. }) if samples == audio.len())
            );
        }
    }

    #[test]
    fn draft_error_keeps_audio_and_cancel_skips_replay() {
        for cancel in [true, false] {
            let flag = AtomicBool::new(false);
            let mut commands = [StreamCmd::Feed(vec![0.2; 8000]), StreamCmd::Cancel]
                .into_iter()
                .peekable();
            let opening = preview_opening(&mut commands, &flag, |_| {
                flag.store(cancel, Ordering::Release);
                false
            });
            assert_eq!(opening, (!cancel).then(|| vec![0.2; 8000]));
            assert!(matches!(commands.next(), Some(StreamCmd::Cancel)));
        }
    }
}
