//! **The 5.1.2 ceiling lane (ceiling fork).** The film's audio still reaches the TV exactly as
//! upstream feeds it (a Dolby Digital track passes through to the optical port untouched). This lane
//! decodes a COPY of the selected track's packets with the bundled FFmpeg and plays two channels on
//! a separate USB sound card through ALSA (`libasound.so.2`, bound at run time):
//!
//! - a real 7.1 track (both the back and the side pairs present): the back pair, discrete;
//! - anything else: a derived height pair, `surround·S + front·F` per side (stereo: `front·F`).
//!
//! Sync: the picture's ~5 Hz position tick ([`position_tick`], from `sf_event`) is extrapolated
//! with the monotonic clock; each 10 ms write compares the next sample's pts with that playhead
//! plus the device's queued delay and the configured offset, and drops or pads samples (a hard
//! resync beyond [`RESYNC_NS`], a smoothed trim beyond [`TRIM_NS`]). No tick for
//! [`TICK_STALE_US`] (pause, stop, seek, speed playback) silences the device at once; it is
//! released after [`RELEASE_AFTER`] idle so other users can open it.
//!
//! Config: `<app dir>/ceiling.conf`, `key=value` lines (`#` comments), read at each stream open:
//! `enabled` (1), `device` (`hw:2,0`), `surround` (0.7), `front` (0.3), `gain` (1.0) and
//! `offset_ms` (0; positive plays the ceiling later). Absent file = these defaults.
//!
//! Fed from both demuxers: direct play (`ff::demux`, the selected track as stored) and the HLS
//! path (`ff::hls_feed_segment`, the server's AAC). Consecutive packets further apart than
//! [`JUMP_NS`] (a seek) drop what is queued, so the lane restarts at the new position.
//!
//! ponytail: 48 kHz tracks only (every film codec the TV meets); a 44.1 kHz track leaves the lane
//! silent and logs it.

use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use plx_base::clock::vclock_us;
use plx_base::eventlog::log;
use plx_media_codecs::ffi::{
    self, AVCodecContext, AVCodecParameters, AVPacket, OFF_AFRAME_NB_CHANNELS, OFF_AFRAME_NB_SAMPLES,
    OFF_AFRAME_SAMPLE_RATE, OFF_FRAME_DATA, OFF_FRAME_FORMAT,
};
use plx_media_codecs::speed_audio::SampleFormat;

plx_base::dynlib! {
    asound: ["libasound.so.2"] {
        fn snd_pcm_open(pcm: *mut *mut c_void, name: *const c_char, stream: c_int, mode: c_int) -> c_int;
        fn snd_pcm_set_params(pcm: *mut c_void, format: c_int, access: c_int, channels: c_uint,
                              rate: c_uint, soft_resample: c_int, latency_us: c_uint) -> c_int;
        fn snd_pcm_writei(pcm: *mut c_void, buf: *const c_void, frames: c_ulong) -> c_long;
        fn snd_pcm_delay(pcm: *mut c_void, delay: *mut c_long) -> c_int;
        fn snd_pcm_recover(pcm: *mut c_void, err: c_int, silent: c_int) -> c_int;
        fn snd_pcm_drop(pcm: *mut c_void) -> c_int;
        fn snd_pcm_prepare(pcm: *mut c_void) -> c_int;
        fn snd_pcm_close(pcm: *mut c_void) -> c_int;
        fn snd_pcm_nonblock(pcm: *mut c_void, nonblock: c_int) -> c_int;
    }
}

const RATE: i64 = 48_000;
const SND_PCM_STREAM_PLAYBACK: c_int = 0;
/// Open without waiting for a busy device (the kernel otherwise blocks until it is free).
const SND_PCM_NONBLOCK: c_int = 1;
const SND_PCM_FORMAT_S16_LE: c_int = 2;
const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
/// The device buffer; also the silence written after `prepare`, so playback starts at once with a
/// known delay instead of waiting for the start threshold.
const LATENCY_US: u32 = 100_000;
/// One write: 10 ms.
const CHUNK_FRAMES: usize = 480;
/// Error beyond which the lane jumps straight to the playhead (start, seek, a long stall).
const RESYNC_NS: i64 = 120_000_000;
/// Smoothed error beyond which the lane trims (clock drift between the TV and the USB card).
const TRIM_NS: i64 = 12_000_000;
/// Per-write smoothing of the error (about 5 s time constant at 10 ms writes): the 5 Hz tick carries up
/// to a frame (42 ms) of jitter, which a faster average would chase with audible trims.
const EMA_ALPHA: f64 = 0.002;
/// Ticks come every ~201 ms; two missed means the picture is not advancing.
const TICK_STALE_US: u64 = 450_000;
/// Decode this far past the next write.
const DECODE_LEAD_NS: i64 = 300_000_000;
/// A queued packet this far behind the playhead is skipped undecoded.
const STALE_PACKET_NS: i64 = 500_000_000;
/// Consecutive packets further apart than this, either way, are a seek: drop what is queued.
const JUMP_NS: i64 = 2_000_000_000;
/// Compressed bytes waiting for the lane: everything the demuxer has read ahead of the picture. A TrueHD 7.1
/// track runs to ~18 Mbit/s and 8 MiB overflowed on the TV within seconds of a 4K start.
const INBOX_BYTE_LIMIT: usize = 32 << 20;
/// How often a playing lane logs its timing.
const STATS_EVERY: Duration = Duration::from_secs(30);
const RELEASE_AFTER: Duration = Duration::from_secs(3);
const REOPEN_AFTER: Duration = Duration::from_secs(3);
const MAX_PAD_FRAMES: usize = (RATE as usize) / 5; // 200 ms of silence per write at most

// ---------------------------------------------------------------- config

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub enabled: bool,
    pub device: CString,
    pub surround: f32,
    pub front: f32,
    pub gain: f32,
    pub offset_ns: i64,
}

impl Default for Config {
    fn default() -> Config {
        Config { enabled: true, device: CString::new("hw:2,0").unwrap(), surround: 0.7, front: 0.3, gain: 1.0, offset_ns: 0 }
    }
}

impl Config {
    pub fn parse(text: &str) -> Config {
        let mut c = Config::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            match k {
                "enabled" => c.enabled = !matches!(v, "0" | "false" | "off" | "no"),
                "device" => if let Ok(d) = CString::new(v) { c.device = d },
                "surround" => if let Ok(x) = v.parse() { c.surround = x },
                "front" => if let Ok(x) = v.parse() { c.front = x },
                "gain" => if let Ok(x) = v.parse() { c.gain = x },
                "offset_ms" => if let Ok(x) = v.parse::<i64>() { c.offset_ns = x * 1_000_000 },
                _ => {}
            }
        }
        c
    }

    fn read() -> Config {
        std::fs::read_to_string(plx_base::paths::app_dir().join("ceiling.conf"))
            .map(|t| Config::parse(&t))
            .unwrap_or_default()
    }
}

// ---------------------------------------------------------------- mix (pure)

const FL: u64 = 0x1;
const FR: u64 = 0x2;
const FC: u64 = 0x4;
const BL: u64 = 0x10;
const BR: u64 = 0x20;
const SL: u64 = 0x200;
const SR: u64 = 0x400;

/// Per-output `(input channel, weight)` lists for the left and right ceiling speakers.
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    pub discrete: bool,
    pub left: Vec<(usize, f32)>,
    pub right: Vec<(usize, f32)>,
}

/// The ceiling mix for a frame with native channel `mask` (FFmpeg order: ascending bits) and
/// `channels`, or FFmpeg's default order by count when the mask is 0.
pub fn mix_for(mask: u64, channels: usize, surround: f32, front: f32) -> Mix {
    let pair = |l: usize, r: usize, w: f32| (vec![(l, w)], vec![(r, w)]);
    let derived = |fr: Option<(usize, usize)>, su: Option<(usize, usize)>| {
        let (mut left, mut right) = (Vec::new(), Vec::new());
        if let Some((l, r)) = fr { left.push((l, front)); right.push((r, front)); }
        if let Some((l, r)) = su { left.push((l, surround)); right.push((r, surround)); }
        Mix { discrete: false, left, right }
    };
    if mask == 0 {
        return match channels {
            8 => { let (left, right) = pair(4, 5, 1.0); Mix { discrete: true, left, right } }
            6 => derived(Some((0, 1)), Some((4, 5))),
            c if c >= 2 => derived(Some((0, 1)), None),
            1 => { let (left, right) = pair(0, 0, front); Mix { discrete: false, left, right } }
            _ => derived(None, None),
        };
    }
    let idx = |bit: u64| (mask & bit != 0).then(|| (mask & (bit - 1)).count_ones() as usize);
    if let (Some(bl), Some(br), Some(_), Some(_)) = (idx(BL), idx(BR), idx(SL), idx(SR)) {
        let (left, right) = pair(bl, br, 1.0);
        return Mix { discrete: true, left, right };
    }
    let surr = idx(SL).zip(idx(SR)).or(idx(BL).zip(idx(BR)));
    let fronts = idx(FL).zip(idx(FR));
    if fronts.is_none() && surr.is_none() {
        if let Some(c) = idx(FC) {
            let (left, right) = pair(c, c, front);
            return Mix { discrete: false, left, right };
        }
    }
    derived(fronts, surr)
}

// ---------------------------------------------------------------- sync (pure)

#[derive(Debug, PartialEq)]
pub enum Adjust {
    None,
    /// Drop this many buffered frames (the lane is late).
    Drop(usize),
    /// Write this many frames of silence first (the lane is early).
    Pad(usize),
}

#[derive(Default)]
pub struct SyncState {
    locked: bool,
    ema_ns: f64,
}

impl SyncState {
    /// `err_ns` = pts of the next sample to write − the pts that should be written now.
    pub fn step(&mut self, err_ns: i64) -> Adjust {
        if !self.locked || err_ns.abs() > RESYNC_NS {
            self.locked = true;
            self.ema_ns = 0.0;
            return to_adjust(err_ns);
        }
        self.ema_ns += (err_ns as f64 - self.ema_ns) * EMA_ALPHA;
        if self.ema_ns.abs() > TRIM_NS as f64 {
            let a = to_adjust(self.ema_ns as i64);
            self.ema_ns = 0.0;
            return a;
        }
        Adjust::None
    }

    pub fn unlock(&mut self) {
        self.locked = false;
    }

    /// The smoothed error, ms (positive: the lane is early).
    pub fn smoothed_ms(&self) -> f64 {
        self.ema_ns / 1e6
    }
}

fn to_adjust(err_ns: i64) -> Adjust {
    let frames = (err_ns.unsigned_abs() as i64 * RATE / 1_000_000_000) as usize;
    match (frames, err_ns > 0) {
        (0, _) => Adjust::None,
        (n, true) => Adjust::Pad(n),
        (n, false) => Adjust::Drop(n),
    }
}

fn frames_ns(frames: usize) -> i64 {
    frames as i64 * 1_000_000_000 / RATE
}

// ---------------------------------------------------------------- hooks (demux + callback threads)

struct Ctx(*mut AVCodecContext);
unsafe impl Send for Ctx {}
impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe { ffi::avcodec_free_context(&mut self.0) };
    }
}

enum Msg {
    Open(Ctx, Config),
    Packet(Vec<u8>, i64),
    /// A seek: forget the decoded buffer and the decoder's state.
    Flush,
}

struct Inbox {
    msgs: VecDeque<Msg>,
    bytes: usize,
    overflow_logged: bool,
    last_pts: Option<i64>,
    /// Packets dropped because the inbox was full, since the last stats line.
    overflowed: u32,
}

static INBOX: Mutex<Inbox> = Mutex::new(Inbox { msgs: VecDeque::new(), bytes: 0, overflow_logged: false, last_pts: None, overflowed: 0 });
static WAKE: Condvar = Condvar::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The lane's sound card failed its last open, or was lost. Optimistic (false) until then: the TV's audio
/// runs seconds ahead of the lane opening its card, and those seconds would otherwise fold the back pair.
static DEVICE_FAILED: AtomicBool = AtomicBool::new(false);

/// The ceiling plays this stream's back pair: the AC-3 re-encode (`ac3_reenc.rs`) then leaves it out of the
/// TV's 5.1, else folds it into the sides.
pub fn back_pair_playing() -> bool {
    ACTIVE.load(Ordering::Acquire) && !DEVICE_FAILED.load(Ordering::Acquire)
}
/// `vclock_us` of the last stream open or seek: a position tick from before it belongs to the old position.
static FLUSHED_AT: AtomicU64 = AtomicU64::new(0);
static TICK: Mutex<(i64, u64)> = Mutex::new((0, 0));

fn alsa_loaded() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let ok = asound::load(None).ok();
        log(&format!("ceiling: libasound {}", if ok { "bound" } else { "NOT available - lane off" }));
        ok
    })
}

fn ensure_worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("ceiling".into()).spawn(|| Worker::default().run()) {
            log(&format!("ceiling: worker not started - {e}"));
        }
    });
}

/// The direct-play demuxer opened its audio stream (`par` = that stream's parameters; null = no lane
/// for this playback): set up a decoder for the lane.
///
/// # Safety
/// `par` must be null or point at a live `AVCodecParameters` for the duration of the call.
pub unsafe fn open_stream(par: *const AVCodecParameters) {
    if par.is_null() {
        deactivate();
        return;
    }
    open_decoder((*par).codec_id, par);
}

/// An HLS playback started (`audio` = it feeds audio). Its audio is AAC whose ADTS headers carry the
/// configuration, so one decoder serves every segment and rendition.
pub fn open_hls(audio: bool) {
    if !audio {
        deactivate();
        return;
    }
    unsafe { open_decoder(ffi::AV_CODEC_ID_AAC, std::ptr::null()) };
}

/// # Safety
/// `par` must be null or point at a live `AVCodecParameters` for the duration of the call.
/// No lane for this playback (yet): the previous one's queued packets must never play over it.
fn deactivate() {
    ACTIVE.store(false, Ordering::Release);
    let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
    inbox.msgs.clear();
    inbox.bytes = 0;
    inbox.last_pts = None;
}

unsafe fn open_decoder(codec_id: c_int, par: *const AVCodecParameters) {
    deactivate();
    let cfg = Config::read();
    if !cfg.enabled || !alsa_loaded() {
        return;
    }
    let codec = ffi::avcodec_find_decoder(codec_id);
    let name = CStr::from_ptr(ffi::avcodec_get_name(codec_id)).to_string_lossy().into_owned();
    if codec.is_null() {
        log(&format!("ceiling: no decoder for {name} - lane silent for this stream"));
        return;
    }
    let mut ctx = ffi::avcodec_alloc_context3(codec);
    if ctx.is_null() {
        return;
    }
    if (!par.is_null() && ffi::avcodec_parameters_to_context(ctx, par) < 0)
        || ffi::avcodec_open2(ctx, codec, std::ptr::null_mut()) < 0
    {
        ffi::avcodec_free_context(&mut ctx);
        log(&format!("ceiling: could not open the {name} decoder - lane silent for this stream"));
        return;
    }
    let shape = if par.is_null() {
        "ADTS".to_string()
    } else {
        format!("{}ch {}Hz", (*par).ch_layout.nb_channels, (*par).sample_rate)
    };
    log(&format!("ceiling: stream {name} {shape} -> {:?}", cfg.device));
    ensure_worker();
    let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
    inbox.msgs.clear();
    inbox.bytes = 0;
    inbox.overflow_logged = false;
    inbox.last_pts = None;
    inbox.msgs.push_back(Msg::Open(Ctx(ctx), cfg));
    FLUSHED_AT.store(vclock_us(), Ordering::Release);
    drop(inbox);
    WAKE.notify_one();
    ACTIVE.store(true, Ordering::Release);
}

/// One audio packet of the opened stream (`pts` in the demuxer's ns timeline). Copies the bytes.
///
/// # Safety
/// `data` must point at `size` readable bytes.
pub unsafe fn packet(data: *const u8, size: c_int, pts: i64) {
    if !ACTIVE.load(Ordering::Acquire) || data.is_null() || size <= 0 {
        return;
    }
    let bytes = std::slice::from_raw_parts(data, size as usize).to_vec();
    let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
    if inbox.last_pts.is_some_and(|last| (pts - last).abs() > JUMP_NS) {
        // a seek: what is queued belongs to the old position (a new stream's Open stays)
        inbox.msgs.retain(|m| matches!(m, Msg::Open(..)));
        inbox.bytes = 0;
        inbox.msgs.push_back(Msg::Flush);
        FLUSHED_AT.store(vclock_us(), Ordering::Release);
    }
    inbox.last_pts = Some(pts);
    if inbox.bytes + bytes.len() > INBOX_BYTE_LIMIT {
        if !inbox.overflow_logged {
            inbox.overflow_logged = true;
            log("ceiling: inbox full - dropping packets (lane will resync)");
        }
        inbox.overflowed += 1;
        return;
    }
    inbox.bytes += bytes.len();
    inbox.msgs.push_back(Msg::Packet(bytes, pts));
    drop(inbox);
    WAKE.notify_one();
}

/// The picture's position tick (`sf_event`, LG's library thread): `pts_ns` in the demuxer's timeline.
/// A repeated position (a paused picture, should the tick keep coming) does not refresh it, so it
/// goes stale and the lane falls silent. Never blocks that thread: a contended tick is skipped.
pub fn position_tick(pts_ns: i64) {
    if let Ok(mut t) = TICK.try_lock() {
        if t.0 != pts_ns || t.1 == 0 {
            *t = (pts_ns, vclock_us().max(1));
        }
    }
}

fn playhead_now() -> Option<i64> {
    let (pts, at) = *TICK.lock().ok()?;
    if at == 0
        || at <= FLUSHED_AT.load(Ordering::Acquire) // the old position's tick, before a seek or a new stream
        || crate::shared::FEED_TX.paused.load(Ordering::Acquire)
        || crate::shared::FEED_SHARED.applied_rate_permille.load(Ordering::Relaxed) != crate::shared::RATE_NORMAL
    {
        return None;
    }
    let age = vclock_us().saturating_sub(at);
    (age <= TICK_STALE_US).then(|| pts + age as i64 * 1000)
}

// ---------------------------------------------------------------- worker

struct Decoder {
    ctx: Ctx,
    frame: *mut c_void,
    pkt: *mut AVPacket,
    cfg: Config,
    mix: Option<(u64, usize, Mix)>,
    silent: bool,
    errors: u32,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe {
            ffi::av_frame_free(&mut self.frame);
            ffi::av_packet_free(&mut self.pkt);
        }
    }
}

struct Pcm(*mut c_void);

impl Drop for Pcm {
    fn drop(&mut self) {
        unsafe { snd_pcm_close(self.0) };
    }
}

#[derive(Default)]
struct Worker {
    dec: Option<Decoder>,
    /// Decoded stereo at 48 kHz; `head` is the pts of its first frame.
    buf: VecDeque<[f32; 2]>,
    head: Option<i64>,
    flush: bool,
    pcm: Option<Pcm>,
    running: bool,
    sync: SyncState,
    idle_since: Option<Instant>,
    retry_at: Option<Instant>,
    open_failed_logged: bool,
    out: Vec<i16>,
    /// Timing readout: next stats line, last raw error, and the drop/pad corrections since the last line.
    stats_at: Option<Instant>,
    last_err_ns: i64,
    drops: u32,
    pads: u32,
}

impl Worker {
    fn run(mut self) {
        loop {
            match playhead_now().filter(|_| ACTIVE.load(Ordering::Acquire)) {
                Some(playhead) => self.play(playhead),
                None => self.idle(),
            }
        }
    }

    fn idle(&mut self) {
        if self.running {
            if let Some(p) = &self.pcm {
                unsafe { snd_pcm_drop(p.0) };
            }
            self.running = false;
            self.sync.unlock();
        }
        let since = *self.idle_since.get_or_insert_with(Instant::now);
        if self.pcm.is_some() && since.elapsed() >= RELEASE_AFTER {
            self.pcm = None;
        }
        // take a new stream's Open now; packets wait for the playhead
        let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
        let open = if matches!(inbox.msgs.front(), Some(Msg::Open(..))) { inbox.msgs.pop_front() } else { None };
        if let Some(Msg::Open(ctx, cfg)) = open {
            drop(inbox);
            self.install(ctx, cfg);
            return;
        }
        let _ = WAKE.wait_timeout(inbox, Duration::from_millis(50));
    }

    fn play(&mut self, playhead: i64) {
        self.idle_since = None;
        self.log_stats();
        let Some(cfg) = self.dec.as_ref().map(|d| d.cfg.clone()) else {
            // nothing opened yet: take the Open, if any
            self.fill(i64::MIN);
            if self.dec.is_none() {
                std::thread::sleep(Duration::from_millis(20));
            }
            return;
        };
        if self.pcm.is_none() && !self.open_device(&cfg.device) {
            self.discard_before(playhead); // keep the inbox bounded without decoding for nobody
            std::thread::sleep(Duration::from_millis(50));
            return;
        }
        let pcm = self.pcm.as_ref().unwrap().0;
        if !self.running {
            unsafe { snd_pcm_prepare(pcm) };
            self.running = true;
            self.sync.unlock();
            let silence = vec![0i16; (RATE * LATENCY_US as i64 / 1_000_000) as usize * 2]; // i64: 4.8e9 overflows a 32-bit usize
            if !self.write(&silence) {
                return;
            }
        }
        let mut delay: c_long = 0;
        if unsafe { snd_pcm_delay(pcm, &mut delay) } < 0 {
            delay = 0;
        }
        let target = playhead + frames_ns(delay.max(0) as usize) - cfg.offset_ns; // positive offset: heard later
        self.fill(target + DECODE_LEAD_NS);
        if let Some(head) = self.head {
            self.last_err_ns = head - target;
            match self.sync.step(head - target) {
                Adjust::None => {}
                Adjust::Drop(n) => {
                    self.drops += 1;
                    self.drop_frames(n);
                }
                Adjust::Pad(n) => {
                    self.pads += 1;
                    // early: queue silence only; the next pass measures again with it in the device
                    let silence = vec![0i16; n.min(MAX_PAD_FRAMES) * 2];
                    self.write(&silence);
                    return;
                }
            }
        }
        let n = CHUNK_FRAMES.min(self.buf.len());
        self.out.clear();
        for f in self.buf.drain(..n) {
            for s in f {
                self.out.push((s * cfg.gain * 32767.0).clamp(-32768.0, 32767.0) as i16);
            }
        }
        if let Some(h) = self.head.as_mut() {
            *h += frames_ns(n);
        }
        if self.buf.is_empty() {
            self.head = None;
            self.sync.unlock(); // decoded data ran out: measure afresh when it comes
        }
        self.out.resize(CHUNK_FRAMES * 2, 0); // underrun of decoded data: silence, resync when it comes
        let chunk = std::mem::take(&mut self.out);
        self.write(&chunk);
        self.out = chunk;
    }

    fn open_device(&mut self, dev: &CStr) -> bool {
        if self.retry_at.is_some_and(|t| Instant::now() < t) {
            return false;
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe { snd_pcm_open(&mut p, dev.as_ptr(), SND_PCM_STREAM_PLAYBACK, SND_PCM_NONBLOCK) };
        let r = if r < 0 { r } else {
            // only the open must not wait for a busy device; writes block as the pacing relies on
            let s = unsafe { snd_pcm_nonblock(p, 0) };
            let s = if s < 0 { s } else { unsafe {
                snd_pcm_set_params(p, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 2, RATE as c_uint, 1, LATENCY_US)
            } };
            if s < 0 { unsafe { snd_pcm_close(p) }; }
            s
        };
        if r < 0 {
            if !self.open_failed_logged {
                self.open_failed_logged = true;
                DEVICE_FAILED.store(true, Ordering::Release);
                log(&format!("ceiling: cannot open {dev:?} ({r}) - retrying every {}s", REOPEN_AFTER.as_secs()));
            }
            self.retry_at = Some(Instant::now() + REOPEN_AFTER);
            return false;
        }
        log(&format!("ceiling: {dev:?} open"));
        self.open_failed_logged = false;
        self.pcm = Some(Pcm(p));
        DEVICE_FAILED.store(false, Ordering::Release);
        self.running = false;
        true
    }

    /// Write interleaved stereo; false (and the device closed for a later reopen) on a hard error.
    fn write(&mut self, samples: &[i16]) -> bool {
        let Some(pcm) = self.pcm.as_ref().map(|p| p.0) else { return false };
        let mut off = 0;
        while off < samples.len() {
            let frames = (samples.len() - off) / 2;
            let r = unsafe { snd_pcm_writei(pcm, samples[off..].as_ptr() as *const c_void, frames as c_ulong) };
            if r > 0 {
                off += r as usize * 2;
                continue;
            }
            if r == 0 {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            if unsafe { snd_pcm_recover(pcm, r as c_int, 1) } < 0 {
                log(&format!("ceiling: device lost ({r}) - will reopen"));
                DEVICE_FAILED.store(true, Ordering::Release);
                self.pcm = None;
                self.running = false;
                self.retry_at = Some(Instant::now() + REOPEN_AFTER);
                return false;
            }
            self.sync.unlock(); // an underrun moved the clock: resync
        }
        true
    }

    /// Every [`STATS_EVERY`] while playing: how closely the lane follows the picture, and what it corrected.
    fn log_stats(&mut self) {
        let now = Instant::now();
        if self.stats_at.is_some_and(|t| now < t) {
            return;
        }
        if self.stats_at.is_some() {
            let (queued, overflowed) = {
                let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
                (inbox.bytes, std::mem::take(&mut inbox.overflowed))
            };
            log(&format!(
                "ceiling: timing err={:.1}ms smoothed={:.1}ms drops={} pads={} queued={}KiB overflowed={}",
                self.last_err_ns as f64 / 1e6, self.sync.smoothed_ms(), self.drops, self.pads, queued / 1024, overflowed
            ));
        }
        self.drops = 0;
        self.pads = 0;
        self.stats_at = Some(now + STATS_EVERY);
    }

    /// No device: drop queued packets the picture has passed, undecoded.
    fn discard_before(&mut self, playhead: i64) {
        let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
        let before = inbox.msgs.len();
        inbox.msgs.retain(|m| !matches!(m, Msg::Packet(_, pts) if *pts < playhead));
        if inbox.msgs.len() == before {
            return;
        }
        inbox.bytes = inbox.msgs.iter().map(|m| if let Msg::Packet(b, _) = m { b.len() } else { 0 }).sum();
        drop(inbox);
        self.buf.clear();
        self.head = None;
        self.flush = true;
    }

    fn drop_frames(&mut self, n: usize) {
        let n = n.min(self.buf.len());
        self.buf.drain(..n);
        if let Some(h) = self.head.as_mut() {
            *h += frames_ns(n);
        }
        if self.buf.is_empty() {
            self.head = None;
        }
    }

    fn install(&mut self, ctx: Ctx, cfg: Config) {
        let (frame, pkt) = unsafe { (ffi::av_frame_alloc(), ffi::av_packet_alloc()) };
        self.buf.clear();
        self.head = None;
        self.flush = false;
        self.sync.unlock();
        self.dec = None;
        if frame.is_null() || pkt.is_null() {
            unsafe {
                let (mut f, mut p) = (frame, pkt);
                ffi::av_frame_free(&mut f);
                ffi::av_packet_free(&mut p);
            }
            return;
        }
        self.dec = Some(Decoder { ctx, frame, pkt, cfg, mix: None, silent: false, errors: 0 });
    }

    /// Decode queued packets until the buffer reaches `until` (pts) or the inbox is empty.
    fn fill(&mut self, until: i64) {
        loop {
            let end = self.head.map(|h| h + frames_ns(self.buf.len()));
            let full = self.dec.is_some() && end.is_some_and(|e| e >= until);
            let msg = {
                let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
                // a full buffer still takes a seek's Flush or a new stream's Open at once
                if full && matches!(inbox.msgs.front(), None | Some(Msg::Packet(..))) {
                    return;
                }
                let m = inbox.msgs.pop_front();
                if let Some(Msg::Packet(b, _)) = &m {
                    inbox.bytes -= b.len();
                }
                m
            };
            match msg {
                None => return,
                Some(Msg::Open(ctx, cfg)) => {
                    self.install(ctx, cfg);
                    if until == i64::MIN {
                        return; // only the Open was wanted: decode when the playhead says what
                    }
                }
                Some(Msg::Flush) => {
                    self.buf.clear();
                    self.head = None;
                    self.flush = true;
                    self.sync.unlock();
                }
                Some(Msg::Packet(bytes, pts)) => {
                    if until != i64::MIN && pts < until - DECODE_LEAD_NS - STALE_PACKET_NS {
                        // long behind the playhead (a seek, a stall): skip it undecoded
                        self.buf.clear();
                        self.head = None;
                        self.flush = true;
                        continue;
                    }
                    self.decode(&bytes, pts);
                }
            }
        }
    }

    fn decode(&mut self, bytes: &[u8], pts: i64) {
        let Some(d) = self.dec.as_mut() else { return };
        if d.silent {
            return;
        }
        unsafe {
            if self.flush {
                ffi::avcodec_flush_buffers(d.ctx.0);
                self.flush = false;
            }
            (*d.pkt).data = bytes.as_ptr() as *mut u8; // not ref-counted: send_packet copies it
            (*d.pkt).size = bytes.len() as c_int;
            (*d.pkt).pts = ffi::AV_NOPTS_VALUE;
            let r = ffi::avcodec_send_packet(d.ctx.0, d.pkt);
            (*d.pkt).data = std::ptr::null_mut();
            (*d.pkt).size = 0;
            if r < 0 {
                d.errors += 1;
                if d.errors == 1 || d.errors % 500 == 0 {
                    log(&format!("ceiling: send_packet failed ({r}), {} so far", d.errors));
                }
                return;
            }
            let mut first = Some(pts);
            loop {
                let r = ffi::avcodec_receive_frame(d.ctx.0, d.frame);
                if r == ffi::AVERROR_EAGAIN || r == ffi::AVERROR_EOF || r < 0 {
                    return;
                }
                let base = d.frame as *const u8;
                let rate = *(base.add(OFF_AFRAME_SAMPLE_RATE) as *const c_int);
                if rate as i64 != RATE {
                    d.silent = true;
                    log(&format!("ceiling: {rate} Hz track - lane silent (48 kHz only)"));
                    return;
                }
                let nb = (*(base.add(OFF_AFRAME_NB_SAMPLES) as *const c_int)).max(0) as usize;
                let channels = (*(base.add(OFF_AFRAME_NB_CHANNELS) as *const c_int)).max(0) as usize;
                if channels > 8 {
                    // planes past the 8th live in extended_data; never index past `data[8]`
                    d.silent = true;
                    log(&format!("ceiling: {channels}-channel track - lane silent (8 at most)"));
                    return;
                }
                let mask = ffi::frame_channel_mask(base);
                let Some((fmt, planar)) = SampleFormat::from_av(*(base.add(OFF_FRAME_FORMAT) as *const c_int)) else {
                    continue;
                };
                if !d.mix.as_ref().is_some_and(|(m, c, _)| *m == mask && *c == channels) {
                    let mix = mix_for(mask, channels, d.cfg.surround, d.cfg.front);
                    log(&format!("ceiling: layout mask={mask:#x} ch={channels} -> {}",
                                 if mix.discrete { "discrete back pair" } else { "derived height" }));
                    d.mix = Some((mask, channels, mix));
                }
                let mix = &d.mix.as_ref().unwrap().2;
                let data = base.add(OFF_FRAME_DATA) as *const *const u8;
                let width = fmt.bytes();
                let at = |ch: usize, i: usize| -> f32 {
                    let (plane, idx) = if planar { (*data.add(ch), i) } else { (*data, i * channels + ch) };
                    read_sample(plane, idx, width, fmt)
                };
                // continuity: a packet whose pts is far from where the buffer ends starts afresh
                if let Some(p) = first.take() {
                    let end = self.head.map(|h| h + frames_ns(self.buf.len()));
                    match end {
                        Some(e) if (p - e).abs() <= 100_000_000 => {}
                        _ => {
                            self.buf.clear();
                            self.head = Some(p);
                        }
                    }
                }
                for i in 0..nb {
                    let l: f32 = mix.left.iter().map(|&(c, w)| at(c, i) * w).sum();
                    let r: f32 = mix.right.iter().map(|&(c, w)| at(c, i) * w).sum();
                    self.buf.push_back([l, r]);
                }
            }
        }
    }
}

pub(crate) unsafe fn read_sample(plane: *const u8, idx: usize, width: usize, fmt: SampleFormat) -> f32 {
    let p = plane.add(idx * width);
    match fmt {
        SampleFormat::U8 => (*p as f32 - 128.0) / 128.0,
        SampleFormat::S16 => std::ptr::read_unaligned(p as *const i16) as f32 / 32768.0,
        SampleFormat::S32 => std::ptr::read_unaligned(p as *const i32) as f32 / 2_147_483_648.0,
        SampleFormat::Flt => std::ptr::read_unaligned(p as *const f32),
        SampleFormat::Dbl => std::ptr::read_unaligned(p as *const f64) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn true_7_1_takes_the_back_pair_discrete() {
        // FFmpeg 7.1: FL FR FC LFE BL BR SL SR
        let m = mix_for(0x63F, 8, 0.7, 0.3);
        assert!(m.discrete);
        assert_eq!((m.left, m.right), (vec![(4, 1.0)], vec![(5, 1.0)]));
    }

    #[test]
    fn side_5_1_derives_height_from_sides_and_fronts() {
        // 5.1(side): FL FR FC LFE SL SR
        let m = mix_for(0x60F, 6, 0.7, 0.3);
        assert!(!m.discrete);
        assert_eq!((m.left, m.right), (vec![(0, 0.3), (4, 0.7)], vec![(1, 0.3), (5, 0.7)]));
    }

    #[test]
    fn back_5_1_uses_the_back_pair_as_surrounds() {
        let m = mix_for(0x3F, 6, 0.7, 0.3);
        assert_eq!((m.left, m.right), (vec![(0, 0.3), (4, 0.7)], vec![(1, 0.3), (5, 0.7)]));
    }

    #[test]
    fn stereo_and_mono_and_unknown_order() {
        assert_eq!(mix_for(0x3, 2, 0.7, 0.3).left, vec![(0, 0.3)]);
        assert_eq!(mix_for(0x4, 1, 0.7, 0.3).right, vec![(0, 0.3)]);
        assert!(mix_for(0, 8, 0.7, 0.3).discrete);
        assert_eq!(mix_for(0, 6, 0.7, 0.3).right, vec![(1, 0.3), (5, 0.7)]);
    }

    #[test]
    fn sync_resyncs_then_trims_only_a_persistent_error() {
        let mut s = SyncState::default();
        assert_eq!(s.step(-50_000_000), Adjust::Drop(2400)); // first step: jump
        assert_eq!(s.step(5_000_000), Adjust::None); // jitter inside the band is ignored
        let mut trimmed = None;
        for _ in 0..2000 {
            if let Adjust::Pad(n) = s.step(20_000_000) { trimmed = Some(n); break; }
        }
        assert!(trimmed.is_some_and(|n| n > 0 && n <= 960), "a steady +20 ms error is trimmed: {trimmed:?}");
        assert_eq!(s.step(-RESYNC_NS - 1), Adjust::Drop(5760)); // a seek-sized jump resyncs at once
    }

    #[test]
    fn a_seek_drops_the_queued_packets_and_flushes() {
        ACTIVE.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(2)); // the clock's origin is its first call: get past 0
        let t0 = vclock_us();
        let b = [0u8; 4];
        unsafe {
            packet(b.as_ptr(), 4, 600_000_000_000);
            packet(b.as_ptr(), 4, 600_032_000_000);
            packet(b.as_ptr(), 4, 590_000_000_000); // back 10 s
        }
        let mut inbox = INBOX.lock().unwrap();
        let kinds: Vec<&str> = inbox.msgs.iter().map(|m| match m {
            Msg::Flush => "flush",
            Msg::Packet(_, p) if *p == 590_000_000_000 => "new",
            Msg::Packet(..) => "old",
            Msg::Open(..) => "open",
        }).collect();
        assert_eq!((kinds, inbox.bytes), (vec!["flush", "new"], 4));
        assert!(FLUSHED_AT.load(Ordering::Acquire) >= t0, "the seek marks older ticks stale");
        inbox.msgs.clear();
        inbox.bytes = 0;
        inbox.last_pts = None;
        ACTIVE.store(false, Ordering::Release);
    }

    #[test]
    fn config_parses_and_defaults() {
        let c = Config::parse("# ceiling\ndevice = hw:3,0\nsurround=0.5\noffset_ms=-20\nbogus\nenabled=1\n");
        assert_eq!(c.device.to_str().unwrap(), "hw:3,0");
        assert_eq!((c.surround, c.front, c.offset_ns), (0.5, 0.3, -20_000_000));
        assert!(!Config::parse("enabled=0").enabled);
        assert_eq!(Config::parse(""), Config::default());
    }
}
