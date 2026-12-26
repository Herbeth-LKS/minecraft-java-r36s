//! Ogg/Vorbis sound decoding and bounded LRU buffer cache.
use super::{DecodeLimits, DecodedPcm, PcmSamples, ResourceSource, StreamPcm, pieces};
use std::collections::HashMap;
use std::sync::Arc;
use symphonia::core::{codecs::Decoder, formats::FormatReader};

/// Decoded interleaved samples, their rate and channel count (`None`: the file did not load).
pub(super) type Samples = Option<PcmSamples>;

/// Decoded static sounds (`SoundBufferLibrary`'s buffers), dropped least
/// recently used first past `CACHE_BYTES`: kept forever, every sound heard in
/// a session stayed (up to 1.4 GiB of samples, villages playing hundreds).
#[derive(Default)]
pub(super) struct SoundCache {
    pub(super) entries: HashMap<String, (Samples, u64)>,
    pub(super) bytes: usize,
    clock: u64,
}

pub(super) const CACHE_BYTES: usize = 64 << 20;

impl SoundCache {
    pub(super) fn get(&mut self, key: &str) -> Option<Samples> {
        self.clock += 1;
        let entry = self.entries.get_mut(key)?;
        entry.1 = self.clock;
        Some(entry.0.clone())
    }
    pub(super) fn insert(&mut self, key: String, samples: Samples) {
        self.clock += 1;
        self.bytes += Self::size(&samples);
        if let Some((old, _)) = self.entries.insert(key, (samples, self.clock)) {
            self.bytes -= Self::size(&old);
        }
        while self.bytes > CACHE_BYTES && self.entries.len() > 1 {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some((gone, _)) = self.entries.remove(&oldest) {
                self.bytes -= Self::size(&gone);
            }
        }
    }
    fn size(samples: &Samples) -> usize {
        samples
            .as_ref()
            .map_or(0, |(s, _, _)| s.len() * std::mem::size_of::<f32>())
    }
}

/// An Ogg/Vorbis file open for decoding.
struct Track {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    id: u32,
    rate: u32,
    channels: usize,
}

impl Track {
    fn open(
        source: &ResourceSource,
        path: &str,
        limits: DecodeLimits,
        cancelled: &impl Fn() -> bool,
    ) -> Option<Self> {
        use symphonia::core::{
            codecs::DecoderOptions, formats::FormatOptions, io::MediaSourceStream,
            meta::MetadataOptions, probe::Hint,
        };
        if cancelled() {
            return None;
        }
        let file = std::io::Cursor::new(source.read_limited(path, limits.encoded_bytes).ok()?);
        if cancelled() {
            return None;
        }
        let stream = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        hint.with_extension("ogg");
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                stream,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .ok()?;
        let format = probed.format;
        let track = format.default_track()?;
        let decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .ok()?;
        Some(Self {
            id: track.id,
            rate: track.codec_params.sample_rate?,
            channels: track.codec_params.channels?.count(),
            format,
            decoder,
        })
    }

    /// Adds the next packet's samples to `pcm`: whether there was one, or None for a file whose
    /// sound can't go on.
    fn next(
        &mut self,
        pcm: &mut DecodedPcm,
        reservation: Option<&mut StreamPcm>,
        cancelled: &impl Fn() -> bool,
    ) -> Option<bool> {
        let Ok(packet) = self.format.next_packet() else {
            return Some(false);
        };
        if packet.track_id() == self.id
            && let Ok(symphonia::core::audio::AudioBufferRef::F32(buffer)) =
                self.decoder.decode(&packet)
        {
            pcm.append(&buffer, reservation, cancelled)?;
        }
        Some(true)
    }
}

pub(super) fn decode(
    source: &ResourceSource,
    path: &str,
    limits: DecodeLimits,
    mut reservation: Option<&mut StreamPcm>,
    cancelled: impl Fn() -> bool,
) -> Option<(Vec<f32>, u32, u16)> {
    let mut track = Track::open(source, path, limits, &cancelled)?;
    let mut pcm = DecodedPcm::new(track.rate, track.channels, limits)?;
    while !cancelled() {
        if !track.next(&mut pcm, reservation.as_deref_mut(), &cancelled)? {
            break;
        }
    }
    if cancelled() || pcm.samples.is_empty() {
        return None;
    }
    // Long tracks should stop charging growth slack as soon as they enter the mixer.
    pcm.samples.shrink_to_fit();
    if let Some(reservation) = reservation {
        reservation.trim(pcm.samples.capacity());
    }
    Some((pcm.samples, pcm.rate, pcm.source_channels.min(2) as u16))
}

/// Decodes a file as it plays (`pieces`): `start` gets the first piece and where the others come
/// from, once a second one waits. Returns when all of it was handed on, or nobody listens.
pub(super) fn decode_pieces(
    source: &ResourceSource,
    path: &str,
    limits: DecodeLimits,
    cancelled: impl Fn() -> bool,
    start: impl FnOnce(PcmSamples, pieces::Pieces),
) -> Option<()> {
    let mut track = Track::open(source, path, limits, &cancelled)?;
    let mut pcm = DecodedPcm::new(track.rate, track.channels, limits)?;
    let channels = track.channels.min(2);
    let hop = track.rate as usize;
    let whole = (hop + pieces::OVERLAP) * channels;
    let (feed, waiting) = pieces::channel(hop);
    let mut start = Some((start, waiting));
    let mut first = None;
    let rate = track.rate;
    let as_sound = |samples| (samples, rate, channels as u16);
    let mut more = true;
    while more {
        // Once it plays, a sound that stops lets go of its end (`Feed::send`).
        if start.is_some() && cancelled() {
            return None;
        }
        // A file broken halfway plays up to there.
        more = track.next(&mut pcm, None, &cancelled).unwrap_or(false);
        while pcm.samples.len() >= whole || !more {
            let len = pcm.samples.len().min(whole);
            // The end may hold only what the piece before had.
            if len > pieces::OVERLAP * channels || first.is_none() {
                let piece = &pcm.samples[..len];
                if first.is_none() && start.is_some() {
                    if piece.is_empty() {
                        return None;
                    }
                    first = Some(Some(Arc::new(piece.to_vec())));
                } else {
                    if !feed.send(piece) {
                        return Some(());
                    }
                    if let Some((start, waiting)) = start.take()
                        && let Some(first) = first.as_mut().and_then(Option::take)
                    {
                        start(as_sound(first), waiting);
                    }
                }
            }
            if len < whole {
                break;
            }
            pcm.samples.drain(..hop * channels);
        }
    }
    if let Some((start, waiting)) = start.take()
        && let Some(first) = first.and_then(|mut first| first.take())
    {
        start(as_sound(first), waiting);
    }
    if feed.late() > 0 {
        log::info!("Horizon: {path} waited for its decoder {} times", feed.late());
    }
    Some(())
}
