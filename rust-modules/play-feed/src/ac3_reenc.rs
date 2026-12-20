//! Ceiling fork: a Dolby TrueHD track, which LG's pipeline cannot decode, decoded here and re-encoded to
//! AC-3 5.1(side) at 640 kbit/s for the TV, so Force Direct Play plays it and the optical output carries
//! Dolby Digital. The 5.1 keeps the front, centre, LFE and side channels. A 7.1 track's back pair is left
//! to the ceiling lane (`ceiling.rs`, which decodes the same track) while that lane plays, and folded into
//! the sides at -3 dB while it does not; a 6.1 back centre goes to both sides at -3 dB. The Load declares
//! `AC3` for TrueHD (`audio_payload_codec`); Force Direct Play admits it (`devcaps::app_reencodes`).
//! ponytail: wide, top and second-LFE channels (not in film TrueHD layouts) are dropped.

use std::os::raw::{c_char, c_int, c_void};

use plx_base::eventlog::log;
use plx_media_codecs::ffi::{
    self, AVCodecContext, AVCodecParameters, AVPacket, OFF_AFRAME_CH_MASK, OFF_AFRAME_CH_ORDER,
    OFF_AFRAME_NB_CHANNELS, OFF_AFRAME_NB_SAMPLES, OFF_AFRAME_SAMPLE_RATE, OFF_FRAME_DATA, OFF_FRAME_FORMAT,
    OFF_FRAME_PTS,
};
use plx_media_codecs::speed_audio::SampleFormat;

/// The one codec re-encoded here (FFmpeg's name, PMS's spelling too).
pub const REENCODED: &str = "truehd";

const RATE: i64 = 48_000;
/// Samples per AC-3 frame: exactly 32 ms at 48 kHz.
const FRAME: usize = 1536;
const FRAME_NS: i64 = 32_000_000;
const OUT_CH: usize = 6;
const AV_SAMPLE_FMT_FLTP: c_int = 8;
const CH_ORDER_NATIVE: c_int = 1;
const MASK_5_1_SIDE: u64 = 0x60f;
/// A packet further than this from where the queue ends re-anchors the queue (lost packets).
const DRIFT_NS: i64 = 30_000_000;
/// ...and one this far away is a seek: the decoder is flushed too.
const SEEK_NS: i64 = 500_000_000;

const FL: u64 = 0x1;
const FR: u64 = 0x2;
const FC: u64 = 0x4;
const LFE: u64 = 0x8;
const BL: u64 = 0x10;
const BR: u64 = 0x20;
const BC: u64 = 0x100;
const SL: u64 = 0x200;
const SR: u64 = 0x400;
const FOLD: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Where a source channel `bit` of layout `mask` goes in the 5.1(side) output (FL FR FC LFE SL SR), and
/// at what gain. A back pair is the surround pair of a layout without sides; beside sides it is the
/// ceiling's (`back_elsewhere`), or folded into the sides at -3 dB.
fn route(mask: u64, bit: u64, back_elsewhere: bool) -> &'static [(usize, f32)] {
    let has_side = mask & (SL | SR) != 0;
    match bit {
        FL => &[(0, 1.0)],
        FR => &[(1, 1.0)],
        FC => &[(2, 1.0)],
        LFE => &[(3, 1.0)],
        SL => &[(4, 1.0)],
        SR => &[(5, 1.0)],
        BL if !has_side => &[(4, 1.0)],
        BR if !has_side => &[(5, 1.0)],
        BL | BR if back_elsewhere => &[],
        BL => &[(4, FOLD)],
        BR => &[(5, FOLD)],
        BC => &[(4, FOLD), (5, FOLD)],
        _ => &[],
    }
}

/// The routes of every source channel, in channel order; a layout with no mask is read as FFmpeg's
/// default for its count.
fn routes(mask: u64, channels: usize, back_elsewhere: bool) -> Vec<&'static [(usize, f32)]> {
    let mask = match (mask, channels) {
        (m, _) if m != 0 => m,
        (_, 1) => FC,
        (_, 2) => FL | FR,
        (_, 6) => MASK_5_1_SIDE,
        (_, 8) => MASK_5_1_SIDE | BL | BR,
        (_, n) => (1u64 << n.min(63)) - 1,
    };
    (0..64).map(|b| 1u64 << b).filter(|b| mask & b != 0).take(channels).map(|b| route(mask, b, back_elsewhere)).collect()
}

pub struct Ac3Reencoder {
    dec: *mut AVCodecContext,
    enc: *mut AVCodecContext,
    dframe: *mut c_void,
    eframe: *mut c_void,
    din: *mut AVPacket,
    eout: *mut AVPacket,
    /// Decoded 5.1 samples waiting for a whole AC-3 frame, one plane per output channel.
    queue: [Vec<f32>; OUT_CH],
    /// pts (ns) of the first queued sample; None until a run starts.
    head: Option<i64>,
    out: Vec<(i64, Vec<u8>)>,
    errors: u32,
    back_elsewhere: Option<bool>,
}

// Owned by the one demux thread that opened it.
unsafe impl Send for Ac3Reencoder {}

impl Drop for Ac3Reencoder {
    fn drop(&mut self) {
        unsafe {
            ffi::av_frame_free(&mut self.dframe);
            ffi::av_frame_free(&mut self.eframe);
            ffi::av_packet_free(&mut self.din);
            ffi::av_packet_free(&mut self.eout);
            ffi::avcodec_free_context(&mut self.dec);
            ffi::avcodec_free_context(&mut self.enc);
        }
    }
}

impl Ac3Reencoder {
    /// Open the decoder for `par`'s track and the AC-3 encoder; Err says why not.
    pub unsafe fn open(par: *const AVCodecParameters) -> Result<Ac3Reencoder, String> {
        if i64::from((*par).sample_rate) != RATE {
            return Err(format!("{} Hz track (the re-encode takes 48 kHz)", (*par).sample_rate));
        }
        let dcodec = ffi::avcodec_find_decoder((*par).codec_id);
        let ecodec = ffi::avcodec_find_encoder_by_name(b"ac3\0".as_ptr() as *const c_char);
        if dcodec.is_null() || ecodec.is_null() {
            return Err(format!("no {} in this FFmpeg", if dcodec.is_null() { "decoder" } else { "AC-3 encoder" }));
        }
        // Drop frees whatever was allocated, so every early return below cleans up.
        let me = Ac3Reencoder {
            dec: ffi::avcodec_alloc_context3(dcodec),
            enc: ffi::avcodec_alloc_context3(ecodec),
            dframe: ffi::av_frame_alloc(),
            eframe: ffi::av_frame_alloc(),
            din: ffi::av_packet_alloc(),
            eout: ffi::av_packet_alloc(),
            queue: Default::default(),
            head: None,
            out: Vec::new(),
            errors: 0,
            back_elsewhere: None,
        };
        if me.dec.is_null() || me.enc.is_null() || me.dframe.is_null() || me.eframe.is_null() || me.din.is_null() || me.eout.is_null() {
            return Err("out of memory".into());
        }
        if ffi::avcodec_parameters_to_context(me.dec, par) < 0 || ffi::avcodec_open2(me.dec, dcodec, std::ptr::null_mut()) < 0 {
            return Err("the decoder did not open".into());
        }
        // The encoder's shape goes in through AVCodecParameters (no AVCodecContext offsets): FFmpeg 9 has no
        // `sample_fmt` AVOption, and `avcodec_parameters_to_context` copies format, layout, rate and bit rate.
        let mut shape = ffi::avcodec_parameters_alloc();
        if shape.is_null() {
            return Err("out of memory".into());
        }
        (*shape).codec_type = ffi::AVMEDIA_TYPE_AUDIO;
        (*shape).format = AV_SAMPLE_FMT_FLTP;
        (*shape).sample_rate = RATE as c_int;
        (*shape).bit_rate = 640_000;
        (*shape).ch_layout.order = CH_ORDER_NATIVE;
        (*shape).ch_layout.nb_channels = OUT_CH as c_int;
        (*shape).ch_layout.u_mask = MASK_5_1_SIDE;
        let r = ffi::avcodec_parameters_to_context(me.enc, shape);
        ffi::avcodec_parameters_free(&mut shape);
        if r < 0 {
            return Err(format!("the AC-3 encoder refused 5.1(side) fltp 48 kHz ({r})"));
        }
        // `time_base` is still an AVOption, as `venc` sets it
        if ffi::av_opt_set(me.enc as *mut c_void, b"time_base\0".as_ptr() as *const c_char, b"1/48000\0".as_ptr() as *const c_char, 0) < 0 {
            return Err("the AC-3 encoder refused time_base=1/48000".into());
        }
        if ffi::avcodec_open2(me.enc, ecodec, std::ptr::null_mut()) < 0 {
            return Err("the AC-3 encoder did not open".into());
        }
        let f = me.eframe as *mut u8;
        *(f.add(OFF_AFRAME_NB_SAMPLES) as *mut c_int) = FRAME as c_int;
        *(f.add(OFF_FRAME_FORMAT) as *mut c_int) = AV_SAMPLE_FMT_FLTP;
        *(f.add(OFF_AFRAME_SAMPLE_RATE) as *mut c_int) = RATE as c_int;
        *(f.add(OFF_AFRAME_CH_ORDER) as *mut c_int) = CH_ORDER_NATIVE;
        *(f.add(OFF_AFRAME_NB_CHANNELS) as *mut c_int) = OUT_CH as c_int;
        std::ptr::write_unaligned(f.add(OFF_AFRAME_CH_MASK) as *mut u64, MASK_5_1_SIDE);
        if ffi::av_frame_get_buffer(me.eframe, 0) < 0 {
            return Err("no AC-3 frame buffer".into());
        }
        Ok(me)
    }

    fn queued(&self) -> usize {
        self.queue[0].len()
    }

    /// Drop the queued samples; `seek` also flushes the decoder (ff.rs calls it on every seek).
    pub fn restart(&mut self, seek: bool) {
        self.queue.iter_mut().for_each(Vec::clear);
        self.head = None;
        if seek {
            unsafe { ffi::avcodec_flush_buffers(self.dec) };
        }
    }

    /// Decode one packet at `pts` (ns); returns the AC-3 frames now complete, each with its pts.
    pub unsafe fn push(&mut self, data: *const u8, size: c_int, pts: i64) -> &[(i64, Vec<u8>)] {
        self.out.clear();
        if data.is_null() || size <= 0 {
            return &self.out; // an empty packet would put the decoder into its drain (EOF) state
        }
        if let Some(head) = self.head {
            let off = (pts - (head + self.queued() as i64 * 1_000_000_000 / RATE)).abs();
            if off > DRIFT_NS {
                self.restart(off > SEEK_NS);
            }
        }
        if self.queued() == 0 {
            // the next decoded sample is this packet's first (a packet before a major sync decodes to nothing)
            self.head = Some(pts);
        }
        (*self.din).data = data as *mut u8; // not ref-counted: send_packet copies it
        (*self.din).size = size;
        (*self.din).pts = ffi::AV_NOPTS_VALUE;
        let r = ffi::avcodec_send_packet(self.dec, self.din);
        (*self.din).data = std::ptr::null_mut();
        (*self.din).size = 0;
        if r < 0 {
            self.error(&format!("decode {r}"));
            return &self.out;
        }
        while ffi::avcodec_receive_frame(self.dec, self.dframe) >= 0 {
            self.take_frame();
        }
        while self.queued() >= FRAME {
            self.encode();
        }
        &self.out
    }

    unsafe fn take_frame(&mut self) {
        let f = self.dframe as *const u8;
        let nb = (*(f.add(OFF_AFRAME_NB_SAMPLES) as *const c_int)).max(0) as usize;
        let channels = (*(f.add(OFF_AFRAME_NB_CHANNELS) as *const c_int)).clamp(0, 8) as usize;
        let Some((fmt, planar)) = SampleFormat::from_av(*(f.add(OFF_FRAME_FORMAT) as *const c_int)) else {
            return;
        };
        let back_elsewhere = crate::ceiling::back_pair_playing();
        if self.back_elsewhere != Some(back_elsewhere) {
            self.back_elsewhere = Some(back_elsewhere);
            log(&format!(
                "ac3: back pair {}",
                if back_elsewhere { "on the ceiling" } else { "folded into the sides (ceiling not playing)" }
            ));
        }
        let routes = routes(ffi::frame_channel_mask(f), channels, back_elsewhere);
        let data = f.add(OFF_FRAME_DATA) as *const *const u8;
        let width = fmt.bytes();
        let start = self.queued();
        self.queue.iter_mut().for_each(|q| q.resize(start + nb, 0.0));
        for (c, r) in routes.iter().enumerate() {
            for &(o, w) in r.iter() {
                for i in 0..nb {
                    let (plane, idx) = if planar { (*data.add(c), i) } else { (*data, i * channels + c) };
                    self.queue[o][start + i] += crate::ceiling::read_sample(plane, idx, width, fmt) * w;
                }
            }
        }
    }

    unsafe fn encode(&mut self) {
        let head = self.head.unwrap_or(0);
        self.head = Some(head + FRAME_NS);
        if ffi::av_frame_make_writable(self.eframe) < 0 {
            self.error("frame not writable");
            self.queue.iter_mut().for_each(|q| drop(q.drain(..FRAME)));
            return;
        }
        let planes = (self.eframe as *mut u8).add(OFF_FRAME_DATA) as *const *mut f32;
        for (o, q) in self.queue.iter_mut().enumerate() {
            // a fold can sum past full scale: clip here rather than in the encoder's coefficients
            let plane = std::slice::from_raw_parts_mut(*planes.add(o), FRAME);
            for (d, s) in plane.iter_mut().zip(q.drain(..FRAME)) {
                *d = s.clamp(-1.0, 1.0);
            }
        }
        *((self.eframe as *mut u8).add(OFF_FRAME_PTS) as *mut i64) = head * RATE / 1_000_000_000;
        let r = ffi::avcodec_send_frame(self.enc, self.eframe);
        if r < 0 {
            self.error(&format!("encode {r}"));
            return;
        }
        while ffi::avcodec_receive_packet(self.enc, self.eout) >= 0 {
            let p = &*self.eout;
            let at = if p.pts == ffi::AV_NOPTS_VALUE { head } else { p.pts * 1_000_000_000 / RATE };
            self.out.push((at, std::slice::from_raw_parts(p.data, p.size.max(0) as usize).to_vec()));
            ffi::av_packet_unref(self.eout);
        }
    }

    fn error(&mut self, what: &str) {
        self.errors += 1;
        if self.errors == 1 || self.errors % 500 == 0 {
            log(&format!("ac3: {what} ({} so far)", self.errors));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_7_1_track_sends_its_back_pair_to_the_ceiling_or_folds_it() {
        let m = MASK_5_1_SIDE | BL | BR; // FL FR FC LFE BL BR SL SR
        let on = routes(m, 8, true);
        let want: [&[(usize, f32)]; 8] = [&[(0, 1.0)], &[(1, 1.0)], &[(2, 1.0)], &[(3, 1.0)], &[], &[], &[(4, 1.0)], &[(5, 1.0)]];
        assert_eq!(on, want);
        let off = routes(m, 8, false);
        assert_eq!((off[4], off[5]), (&[(4, FOLD)][..], &[(5, FOLD)][..]));
    }

    #[test]
    fn a_5_1_back_track_keeps_its_surrounds() {
        let m = FL | FR | FC | LFE | BL | BR;
        for ceiling in [true, false] {
            let want: [&[(usize, f32)]; 2] = [&[(4, 1.0)], &[(5, 1.0)]];
            assert_eq!(routes(m, 6, ceiling)[4..], want, "ceiling={ceiling}");
        }
    }

    #[test]
    fn a_layout_without_a_mask_reads_as_the_default_for_its_count() {
        assert_eq!(routes(0, 8, true), routes(MASK_5_1_SIDE | BL | BR, 8, true));
        let want: [&[(usize, f32)]; 2] = [&[(0, 1.0)], &[(1, 1.0)]];
        assert_eq!(routes(0, 2, true), want);
    }

    #[test]
    fn a_6_1_back_centre_goes_to_both_sides() {
        let m = MASK_5_1_SIDE | BC; // FL FR FC LFE BC SL SR
        assert_eq!(routes(m, 7, true)[4], &[(4, FOLD), (5, FOLD)][..]);
    }
}
