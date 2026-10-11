use serde::Serialize;
use std::collections::VecDeque;

pub const FRAME_LENGTH_S: f32 = 0.025;
pub const FRAME_SHIFT_S: f32 = 0.010;

/// Frame shift in milliseconds (10 ms). Used to convert frame counts ↔ ms.
pub const FRAME_SHIFT_MS: u32 = 10;
pub const FRAME_LENGTH_MS: u32 = 25;
pub const FRAME_PER_SECONDS: u32 = 100;

#[derive(Debug, Clone, Serialize)]
pub struct VadConfig {
    pub smooth_window_size: usize,
    pub speech_threshold: f32,
    pub min_speech_frame: usize,
    pub max_speech_frame: usize,
    pub min_silence_frame: usize,
    pub merge_silence_frame: usize,
    pub extend_speech_frame: usize,
    /// Dynamic silence-threshold schedule. Each entry is
    /// `(accumulated_speech_upper_ms, silence_threshold_ms)`: once the current
    /// speech segment has run for that long, silence is cut at the given
    /// threshold. Longer segments thus get tighter silence cuts.
    ///
    /// Empty (default) → a fixed `min_silence_frame` is used (legacy behavior,
    /// fully backward-compatible). Set it to [`FUNASR_OFFLINE_SCHEDULE`] via
    /// `--dynamic-vad` to enable dynamic thresholds.
    pub silence_schedule: Vec<(u32, u32)>,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            smooth_window_size: 5,
            speech_threshold: 0.4,
            min_speech_frame: 20,
            max_speech_frame: 2000,
            min_silence_frame: 20,
            merge_silence_frame: 0,
            extend_speech_frame: 0,
            silence_schedule: Vec::new(),
        }
    }
}

/// FunASR FSMN-VAD offline dynamic silence-threshold schedule.
///
/// Each row: `(accumulated_speech_upper_ms, silence_threshold_ms)`. The longer
/// a speech segment has run, the shorter a silence gap is needed to cut it.
/// Sourced from FunASR's `fsmn_vad_streaming/dynamic_vad.py` `DEFAULT_SILENCE_SCHEDULE`.
pub const FUNASR_OFFLINE_SCHEDULE: &[(u32, u32)] = &[
    (5_000, 2_000),
    (10_000, 1_500),
    (15_000, 1_000),
    (30_000, 800),
    (45_000, 400),
    (u32::MAX, 100),
];

/// Resolve the silence-cut threshold (in frames) for a speech segment that has
/// already accumulated `accumulated_frames`.
fn silence_threshold_for(
    accumulated_frames: usize,
    schedule: &[(u32, u32)],
    fallback: usize,
) -> usize {
    if schedule.is_empty() {
        return fallback;
    }
    let ms = (accumulated_frames as u32).saturating_mul(FRAME_SHIFT_MS);
    schedule
        .iter()
        .find(|(upper_ms, _)| *upper_ms >= ms)
        .map(|(_, thresh_ms)| (*thresh_ms / FRAME_SHIFT_MS) as usize)
        .unwrap_or(fallback)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Silence,
    PossibleSpeech,
    Speech,
    PossibleSilence,
}

/// Offline VAD/AED postprocessor: smoothing → threshold → state machine →
/// merge / extend / long-split. One instance per event (AED runs three of these
/// in parallel; VAD runs one). Mirrors `VadPostprocessor` in the Python source.
#[derive(Debug, Clone)]
pub struct VadPostprocessor {
    pub cfg: VadConfig,
}

impl VadPostprocessor {
    pub fn new(cfg: VadConfig) -> Self {
        Self { cfg }
    }

    pub fn process(&self, raw_probs: &[f32]) -> Vec<i32> {
        if raw_probs.is_empty() {
            return Vec::new();
        }
        let smoothed = smooth_prob(raw_probs, self.cfg.smooth_window_size);
        let binary = apply_threshold(&smoothed, self.cfg.speech_threshold);
        let decisions = smooth_preds_with_state_machine(&binary, &self.cfg);
        let fixed = fix_smooth_window_start(&decisions, self.cfg.smooth_window_size);
        let merged = merge_short_silence_segments(&fixed, self.cfg.merge_silence_frame);
        let extended = extend_speech_segments(&merged, self.cfg.extend_speech_frame);
        split_long_speech_segments(&extended, raw_probs, self.cfg.max_speech_frame)
    }

    pub fn decision_to_segment(&self, decisions: &[i32], wav_dur: Option<f32>) -> Vec<(f32, f32)> {
        let mut segments = Vec::new();
        let mut speech_start: Option<usize> = None;
        for (t, &decision) in decisions.iter().enumerate() {
            if decision == 1 && speech_start.is_none() {
                speech_start = Some(t);
            } else if decision == 0 && speech_start.is_some() {
                let s = speech_start.take().unwrap_or(0);
                segments.push((s as f32 * FRAME_SHIFT_S, t as f32 * FRAME_SHIFT_S));
            }
        }
        if let Some(s) = speech_start {
            let mut end_time = decisions.len() as f32 * FRAME_SHIFT_S + FRAME_LENGTH_S;
            if let Some(dur) = wav_dur {
                end_time = end_time.min(dur);
            }
            segments.push((s as f32 * FRAME_SHIFT_S, end_time));
        }
        segments
            .into_iter()
            .map(|(s, e)| {
                (
                    ((s * 1000.0).round() / 1000.0),
                    ((e * 1000.0).round() / 1000.0),
                )
            })
            .collect()
    }
}

// Legacy module-level wrappers, retained so existing callers / tests still work.
pub fn process_probs(raw_probs: &[f32], cfg: &VadConfig) -> Vec<i32> {
    VadPostprocessor::new(cfg.clone()).process(raw_probs)
}

pub fn decision_to_segment(decisions: &[i32], wav_dur: Option<f32>) -> Vec<(f32, f32)> {
    VadPostprocessor::new(VadConfig::default()).decision_to_segment(decisions, wav_dur)
}

fn smooth_prob(probs: &[f32], smooth_window_size: usize) -> Vec<f64> {
    if smooth_window_size <= 1 {
        return probs.iter().map(|&x| x as f64).collect();
    }
    let mut out = vec![0.0f64; probs.len()];
    let mut window = VecDeque::<f64>::new();
    let mut sum = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        let v = p as f64;
        window.push_back(v);
        sum += v;
        if window.len() > smooth_window_size {
            sum -= window.pop_front().unwrap_or(0.0);
        }
        out[i] = sum / window.len() as f64;
    }
    out
}

fn apply_threshold(probs: &[f64], threshold: f32) -> Vec<i32> {
    let th = threshold as f64;
    probs.iter().map(|&p| (p >= th) as i32).collect()
}

fn smooth_preds_with_state_machine(binary_preds: &[i32], cfg: &VadConfig) -> Vec<i32> {
    if cfg.min_speech_frame == 0 && cfg.min_silence_frame == 0 && cfg.silence_schedule.is_empty() {
        return binary_preds.to_vec();
    }
    let mut decisions = vec![0i32; binary_preds.len()];
    let mut state = VadState::Silence;
    let mut speech_start = -1isize;
    let mut silence_start = -1isize;
    let mut speech_seg_start: usize = 0;

    for (t, &is_speech) in binary_preds.iter().enumerate() {
        match state {
            VadState::Silence => {
                if is_speech == 1 {
                    state = VadState::PossibleSpeech;
                    speech_start = t as isize;
                }
            }
            VadState::PossibleSpeech => {
                if is_speech == 1 {
                    if t as isize - speech_start >= cfg.min_speech_frame as isize {
                        state = VadState::Speech;
                        speech_seg_start = speech_start.max(0) as usize;
                        for v in decisions
                            .iter_mut()
                            .take(t)
                            .skip(speech_start.max(0) as usize)
                        {
                            *v = 1;
                        }
                    }
                } else {
                    state = VadState::Silence;
                    speech_start = -1;
                }
            }
            VadState::Speech => {
                if is_speech == 0 {
                    state = VadState::PossibleSilence;
                    silence_start = t as isize;
                }
            }
            VadState::PossibleSilence => {
                if is_speech == 0 {
                    let accumulated = t.saturating_sub(speech_seg_start);
                    let thresh = silence_threshold_for(
                        accumulated,
                        &cfg.silence_schedule,
                        cfg.min_silence_frame,
                    );
                    if t as isize - silence_start >= thresh as isize {
                        state = VadState::Silence;
                        speech_start = -1;
                        speech_seg_start = 0;
                    }
                } else {
                    state = VadState::Speech;
                    silence_start = -1;
                }
            }
        }

        decisions[t] = if state == VadState::Speech || state == VadState::PossibleSilence {
            1
        } else {
            0
        };
    }
    decisions
}

fn fix_smooth_window_start(decisions: &[i32], smooth_window_size: usize) -> Vec<i32> {
    let mut out = decisions.to_vec();
    for t in 0..decisions.len() {
        if t > 0 && decisions[t - 1] == 0 && decisions[t] == 1 {
            let start = t.saturating_sub(smooth_window_size);
            for v in out.iter_mut().take(t).skip(start) {
                *v = 1;
            }
        }
    }
    out
}

fn merge_short_silence_segments(decisions: &[i32], merge_silence_frame: usize) -> Vec<i32> {
    if merge_silence_frame == 0 {
        return decisions.to_vec();
    }
    let mut out = decisions.to_vec();
    let mut silence_start: Option<usize> = None;
    for t in 0..decisions.len() {
        if t > 0 && decisions[t - 1] == 1 && decisions[t] == 0 && silence_start.is_none() {
            silence_start = Some(t);
        } else if t > 0 && decisions[t - 1] == 0 && decisions[t] == 1 {
            if let Some(s) = silence_start {
                let silence = t - s;
                if silence < merge_silence_frame {
                    for v in out.iter_mut().take(t).skip(s) {
                        *v = 1;
                    }
                }
            }
            silence_start = None;
        }
    }
    out
}

fn extend_speech_segments(decisions: &[i32], extend_speech_frame: usize) -> Vec<i32> {
    if extend_speech_frame == 0 {
        return decisions.to_vec();
    }
    let mut out = vec![0i32; decisions.len()];
    for (t, &v) in decisions.iter().enumerate() {
        if v == 1 {
            let start = t.saturating_sub(extend_speech_frame);
            let end = (t + extend_speech_frame + 1).min(decisions.len());
            for x in out.iter_mut().take(end).skip(start) {
                *x = 1;
            }
        }
    }
    out
}

fn split_long_speech_segments(
    decisions: &[i32],
    probs: &[f32],
    max_speech_frame: usize,
) -> Vec<i32> {
    let mut out = decisions.to_vec();
    for (start_s, end_s) in
        VadPostprocessor::new(VadConfig::default()).decision_to_segment(decisions, None)
    {
        let start = (start_s / FRAME_SHIFT_S) as usize;
        let end = (end_s / FRAME_SHIFT_S) as usize;
        let start = start.min(probs.len());
        let end = end.min(probs.len());
        if end > start && end - start > max_speech_frame {
            let points = find_split_points(&probs[start..end], max_speech_frame);
            for p in points {
                let idx = start + p;
                if idx < out.len() {
                    out[idx] = 0;
                }
            }
        }
    }
    out
}

fn find_split_points(probs: &[f32], max_speech_frame: usize) -> Vec<usize> {
    let mut split_points = Vec::new();
    let length = probs.len();
    let mut start = 0usize;
    while start < length {
        if length - start <= max_speech_frame {
            break;
        }
        let ws = start + max_speech_frame / 2;
        let we = (start + max_speech_frame).min(length);
        let mut min_idx = ws;
        let mut min_v = f32::INFINITY;
        for (i, &v) in probs.iter().enumerate().take(we).skip(ws) {
            if v < min_v {
                min_v = v;
                min_idx = i;
            }
        }
        split_points.push(min_idx);
        start = min_idx + 1;
    }
    split_points
}

#[derive(Debug, Clone)]
pub struct StreamVadFrameResult {
    pub frame_idx: u32,
    pub is_speech: bool,
    pub raw_prob: f32,
    pub smoothed_prob: f32,
    pub is_speech_start: bool,
    pub is_speech_end: bool,
    pub speech_start_frame: i64,
    pub speech_end_frame: i64,
}

/// Streaming VAD postprocessor: one instance per stream. Frame-by-frame API,
/// stateful across calls. Mirrors `StreamVadPostprocessor` in the Python source.
#[derive(Debug, Clone)]
pub struct StreamVadPostprocessor {
    pub cfg: StreamVadConfig,
    frame_cnt: u32,
    smooth_window: VecDeque<f32>,
    smooth_window_sum: f32,
    state: VadState,
    speech_cnt: usize,
    silence_cnt: usize,
    hit_max_speech: bool,
    last_speech_start_frame: i64,
    last_speech_end_frame: i64,
}

/// Streaming-VAD configuration (re-exported for the [`crate::stream_vad`]
/// module). 1:1 with `FireRedStreamVadConfig` upstream.
#[derive(Debug, Clone, Serialize)]
pub struct StreamVadConfig {
    pub smooth_window_size: usize,
    pub speech_threshold: f32,
    pub pad_start_frame: usize,
    pub min_speech_frame: usize,
    pub max_speech_frame: usize,
    pub min_silence_frame: usize,
}

impl Default for StreamVadConfig {
    fn default() -> Self {
        Self {
            smooth_window_size: 5,
            speech_threshold: 0.3,
            pad_start_frame: 5,
            min_speech_frame: 8,
            max_speech_frame: 2000,
            min_silence_frame: 20,
        }
    }
}

impl StreamVadPostprocessor {
    pub fn new(cfg: StreamVadConfig) -> Self {
        Self {
            cfg,
            frame_cnt: 0,
            smooth_window: VecDeque::new(),
            smooth_window_sum: 0.0,
            state: VadState::Silence,
            speech_cnt: 0,
            silence_cnt: 0,
            hit_max_speech: false,
            last_speech_start_frame: -1,
            last_speech_end_frame: -1,
        }
    }

    pub fn reset(&mut self) {
        self.frame_cnt = 0;
        self.smooth_window.clear();
        self.smooth_window_sum = 0.0;
        self.state = VadState::Silence;
        self.speech_cnt = 0;
        self.silence_cnt = 0;
        self.hit_max_speech = false;
        self.last_speech_start_frame = -1;
        self.last_speech_end_frame = -1;
    }

    pub fn process_one_frame(&mut self, raw_prob: f32) -> StreamVadFrameResult {
        self.frame_cnt += 1;
        let smoothed_prob = self.smooth_prob(raw_prob);
        let is_speech_i = self.apply_threshold(smoothed_prob);
        let mut result = StreamVadFrameResult {
            frame_idx: self.frame_cnt,
            is_speech: is_speech_i != 0,
            raw_prob,
            smoothed_prob,
            is_speech_start: false,
            is_speech_end: false,
            speech_start_frame: -1,
            speech_end_frame: -1,
        };
        self.state_transition(is_speech_i, &mut result);
        result
    }

    fn smooth_prob(&mut self, prob: f32) -> f32 {
        if self.smooth_window_size() <= 1 {
            return prob;
        }
        self.smooth_window.push_back(prob);
        self.smooth_window_sum += prob;
        let cap = self.smooth_window_size();
        if self.smooth_window.len() > cap {
            let left = self.smooth_window.pop_front().unwrap_or(0.0);
            self.smooth_window_sum -= left;
        }
        self.smooth_window_sum / self.smooth_window.len() as f32
    }

    fn smooth_window_size(&self) -> usize {
        // Python: `pad_start_frame = max(smooth_window_size, pad_start_frame)` so the
        // pad is always at least the smoothing window. We use max here too.
        self.cfg
            .smooth_window_size
            .max(self.cfg.pad_start_frame)
            .max(1)
    }

    fn apply_threshold(&self, prob: f32) -> i32 {
        (prob >= self.cfg.speech_threshold) as i32
    }

    fn state_transition(&mut self, is_speech: i32, result: &mut StreamVadFrameResult) {
        if self.hit_max_speech {
            result.is_speech_start = true;
            result.speech_start_frame = self.frame_cnt as i64;
            self.last_speech_start_frame = result.speech_start_frame;
            self.hit_max_speech = false;
        }
        match self.state {
            VadState::Silence => {
                if is_speech == 1 {
                    self.state = VadState::PossibleSpeech;
                    self.speech_cnt = 1;
                } else {
                    self.silence_cnt += 1;
                    self.speech_cnt = 0;
                }
            }
            VadState::PossibleSpeech => {
                if is_speech == 1 {
                    self.speech_cnt += 1;
                    if self.speech_cnt >= self.cfg.min_speech_frame {
                        self.state = VadState::Speech;
                        result.is_speech_start = true;
                        let pad = self.smooth_window_size() as i64;
                        let start = (self.frame_cnt as i64 - self.speech_cnt as i64 + 1 - pad)
                            .max(self.last_speech_end_frame + 1)
                            .max(1);
                        result.speech_start_frame = start;
                        self.last_speech_start_frame = start;
                        self.silence_cnt = 0;
                    }
                } else {
                    self.state = VadState::Silence;
                    self.silence_cnt = 1;
                    self.speech_cnt = 0;
                }
            }
            VadState::Speech => {
                self.speech_cnt += 1;
                if is_speech == 1 {
                    self.silence_cnt = 0;
                    if self.speech_cnt >= self.cfg.max_speech_frame {
                        self.hit_max_speech = true;
                        self.speech_cnt = 0;
                        result.is_speech_end = true;
                        result.speech_end_frame = self.frame_cnt as i64;
                        result.speech_start_frame = self.last_speech_start_frame;
                        self.last_speech_start_frame = -1;
                        self.last_speech_end_frame = result.speech_end_frame;
                    }
                } else {
                    self.state = VadState::PossibleSilence;
                    self.silence_cnt = 1;
                }
            }
            VadState::PossibleSilence => {
                self.speech_cnt += 1;
                if is_speech == 1 {
                    self.state = VadState::Speech;
                    self.silence_cnt = 0;
                    if self.speech_cnt >= self.cfg.max_speech_frame {
                        self.hit_max_speech = true;
                        self.speech_cnt = 0;
                        result.is_speech_end = true;
                        result.speech_end_frame = self.frame_cnt as i64;
                        result.speech_start_frame = self.last_speech_start_frame;
                        self.last_speech_start_frame = -1;
                        self.last_speech_end_frame = result.speech_end_frame;
                    }
                } else {
                    self.silence_cnt += 1;
                    if self.silence_cnt >= self.cfg.min_silence_frame {
                        self.state = VadState::Silence;
                        result.is_speech_end = true;
                        result.speech_end_frame = self.frame_cnt as i64;
                        result.speech_start_frame = self.last_speech_start_frame;
                        self.last_speech_end_frame = result.speech_end_frame;
                        self.last_speech_start_frame = -1;
                        self.speech_cnt = 0;
                    }
                }
            }
        }
    }
}

/// Convert a sequence of StreamVadFrameResult into `(start, end)` pairs in
/// seconds, matching `FireRedStreamVad.results_to_timestamps` upstream.
pub fn stream_results_to_timestamps(results: &[StreamVadFrameResult]) -> Vec<(f32, f32)> {
    let mut starts_ends_frame: Vec<(i64, i64)> = Vec::new();
    let mut start: i64 = -1;
    let mut sorted: Vec<&StreamVadFrameResult> = results.iter().collect();
    sorted.sort_by_key(|r| r.frame_idx);
    for r in sorted {
        if r.is_speech_start {
            if start != -1 {
                eprintln!("warning: stream-vad start while already started");
            }
            start = (r.speech_start_frame - 1).max(0);
        } else if r.is_speech_end {
            let end = (r.speech_end_frame - 1).max(0);
            starts_ends_frame.push((start, end));
            start = -1;
        }
    }
    if start != -1 {
        let last_frame_idx = results
            .iter()
            .map(|r| r.frame_idx as i64)
            .max()
            .unwrap_or(0);
        let end = (last_frame_idx - 1).max(0);
        starts_ends_frame.push((start, end));
    }
    let fps = FRAME_PER_SECONDS as f32;
    starts_ends_frame
        .into_iter()
        .map(|(s, e)| (s as f32 / fps, e as f32 / fps))
        .map(|(s, e)| {
            (
                ((s * 1000.0).round() / 1000.0),
                ((e * 1000.0).round() / 1000.0),
            )
        })
        .collect()
}

#[derive(Serialize)]
pub struct VadOutput {
    pub dur: f32,
    pub timestamps: Vec<(f32, f32)>,
    pub wav_path: String,
    pub sample_rate_in: u32,
    pub sample_rate_model: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine_promotes_stable_speech() {
        let cfg = VadConfig {
            min_speech_frame: 3,
            min_silence_frame: 2,
            ..VadConfig::default()
        };
        let b = vec![0, 1, 1, 1, 1, 0, 0, 0];
        let d = smooth_preds_with_state_machine(&b, &cfg);
        assert_eq!(&d[..6], &[0, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn split_long_segments_clamps_end_index_to_probs_len() {
        let probs = vec![0.9f32; 11_304];
        let decisions = vec![1i32; probs.len()];
        let out = split_long_speech_segments(&decisions, &probs, 2_000);
        assert_eq!(out.len(), decisions.len());
    }

    #[test]
    fn silence_threshold_lookup_matches_funasr_offline_table() {
        let sched = FUNASR_OFFLINE_SCHEDULE;
        assert_eq!(silence_threshold_for(0, sched, 999), 200);
        assert_eq!(silence_threshold_for(500, sched, 999), 200);
        assert_eq!(silence_threshold_for(501, sched, 999), 150);
        assert_eq!(silence_threshold_for(1000, sched, 999), 150);
        assert_eq!(silence_threshold_for(1001, sched, 999), 100);
        assert_eq!(silence_threshold_for(1500, sched, 999), 100);
        assert_eq!(silence_threshold_for(1501, sched, 999), 80);
        assert_eq!(silence_threshold_for(3000, sched, 999), 80);
        assert_eq!(silence_threshold_for(3001, sched, 999), 40);
        assert_eq!(silence_threshold_for(4500, sched, 999), 40);
        assert_eq!(silence_threshold_for(4501, sched, 999), 10);
        assert_eq!(silence_threshold_for(7000, sched, 999), 10);
    }

    #[test]
    fn silence_threshold_empty_schedule_falls_back_to_fixed() {
        let empty: &[(u32, u32)] = &[];
        assert_eq!(silence_threshold_for(0, empty, 20), 20);
        assert_eq!(silence_threshold_for(6000, empty, 20), 20);
    }

    #[test]
    fn dynamic_vad_cuts_long_segment_on_short_silence() {
        let speech_frames = 7_000;
        let gap = 50;
        let tail_speech = 50;
        let mut binary = vec![1i32; speech_frames];
        binary.extend(std::iter::repeat_n(0, gap));
        binary.extend(std::iter::repeat_n(1, tail_speech));

        let cfg_legacy = VadConfig {
            min_speech_frame: 1,
            min_silence_frame: 200,
            ..VadConfig::default()
        };
        let d_legacy = smooth_preds_with_state_machine(&binary, &cfg_legacy);
        let cuts_legacy = VadPostprocessor::new(cfg_legacy)
            .decision_to_segment(&d_legacy, None)
            .len();

        let cfg_dyn = VadConfig {
            min_speech_frame: 1,
            min_silence_frame: 200,
            silence_schedule: FUNASR_OFFLINE_SCHEDULE.to_vec(),
            ..VadConfig::default()
        };
        let d_dyn = smooth_preds_with_state_machine(&binary, &cfg_dyn);
        let cuts_dyn = VadPostprocessor::new(cfg_dyn)
            .decision_to_segment(&d_dyn, None)
            .len();

        assert_eq!(cuts_legacy, 1);
        assert_eq!(cuts_dyn, 2);
    }
}
