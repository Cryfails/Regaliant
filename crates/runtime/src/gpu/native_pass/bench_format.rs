//! Standalone little-endian WD-BENCH v1 capture format.
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Seek, SeekFrom, Write};

pub const CAP: u64 = 268_435_456;
const PREAMBLE: &[u8; 10] = b"WDBENCH\0\x01\0";
const FOOTER: u64 = 181;
pub type Digest = [u8; 32];

#[derive(Debug, PartialEq, Eq)]
pub struct Header {
    pub capture_id: String,
    pub trunk_revision: String,
    pub exe_sha256: Digest,
    pub reader_revision: String,
    pub view: u32,
    pub rec_origin: u64,
    pub first_flip: u64,
    pub last_flip: u64,
    pub image_base: u64,
    pub tunes: Vec<(String, String)>,
    pub image_checks: Vec<(u64, Vec<u8>)>,
    pub witness_options: Vec<(String, String)>,
}
#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub struct Key {
    pub recording: u64,
    pub attempt: u64,
    pub submission: u64,
    pub ordinal: u32,
    pub address: u64,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Member {
    pub key: Key,
    pub event_id: u64,
    /// Bits 0 through 4: contested access, fault credit, mapping/page state,
    /// execution hash race, and binding/forwarding.
    pub transcription: u32,
}
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub enum Presence {
    Present,
    Missing,
    Absent,
    Inherited,
    Unconsumed,
    Dropped,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Evidence {
    pub key: Key,
    pub field: String,
    pub presence: Presence,
    pub reason: String,
    pub value: Vec<u8>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Column {
    Unlabeled(u64),
    Count {
        recomputed: u64,
        transcribed: u64,
    },
    Ratio {
        recomputed_num: u64,
        transcribed_num: u64,
        recomputed_den: u64,
        transcribed_den: u64,
    },
    Text(String),
}
#[derive(Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub identity: String,
    pub columns: Vec<(String, Column)>,
}
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub enum Failure {
    Mapping = 1,
    Generation,
    Armed,
    Held,
    Fault,
    Budget,
    Other,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Success(Digest),
    Failed(Failure, String),
}
#[derive(Debug, PartialEq, Eq)]
pub struct Observation {
    pub event_id: u64,
    pub address: u64,
    pub length: u32,
    pub outcome: Outcome,
}

/// Event payloads follow these codes. Payloads are always little-endian.
/// PoolSeed: producer cursor/serial and occupied or pending slots.
/// ChunkEnter, Merge, OwnerShorten, Steal, Extend, Stop, Retry: effective range.
/// GuardWords: first-member raw guard registers. Submission: ordered buffers.
/// SealAttempt: backing probe address, outcome and keep/reject/match.
/// OldOperands: post-guard words and instance location or explicit drop.
/// Decision: race-sensitive outcome and reasons. Member/Release: marker events.
/// Setup, Admission, Open, Exit, Claim: hook arguments and accepted/refused state.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub enum EventKind {
    PoolSeed = 1,
    ChunkEnter,
    MergedShare,
    GuardWords,
    Submission,
    SealAttempt,
    OldOperands,
    Decision,
    Member,
    Release,
    OwnerShorten,
    Steal,
    Extend,
    Stop,
    Retry,
    Setup,
    Admission,
    Open,
    Exit,
    Claim,
}
const EVENT_KINDS: [EventKind; 20] = [
    EventKind::PoolSeed,
    EventKind::ChunkEnter,
    EventKind::MergedShare,
    EventKind::GuardWords,
    EventKind::Submission,
    EventKind::SealAttempt,
    EventKind::OldOperands,
    EventKind::Decision,
    EventKind::Member,
    EventKind::Release,
    EventKind::OwnerShorten,
    EventKind::Steal,
    EventKind::Extend,
    EventKind::Stop,
    EventKind::Retry,
    EventKind::Setup,
    EventKind::Admission,
    EventKind::Open,
    EventKind::Exit,
    EventKind::Claim,
];
#[derive(Debug, PartialEq, Eq)]
pub struct Event {
    pub id: u64,
    pub flip: u64,
    pub producer: u32,
    pub sequence: u32,
    pub walk: u64,
    pub key: Key,
    pub kind: EventKind,
    pub payload: Vec<u8>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Record {
    Header(Header),
    Blob(Digest, Vec<u8>),
    Read(Observation),
    Event(Event),
    Member(Member),
    Witness(Evidence),
    Baseline(Evidence),
    Row(Row),
}
#[derive(Debug, PartialEq, Eq, Clone, Default)]
pub struct Totals {
    /// Tags 1 through 8 in wire order.
    pub records: [u64; 8],
    pub lost: u64,
    /// Header, blob payload, blob index, reads, events (with members),
    /// witnesses, baselines, rows and footer.
    pub bytes: [u64; 9],
}
impl Totals {
    pub fn total_bytes(&self) -> u64 {
        self.bytes.iter().sum()
    }
    fn add_frame(&mut self, tag: u8, size: u64) {
        self.records[usize::from(tag - 1)] += 1;
        match tag {
            1 => self.bytes[0] += size,
            2 => {
                self.bytes[1] += size - 37;
                self.bytes[2] += 37;
            }
            3 => self.bytes[3] += size,
            4 | 5 => self.bytes[4] += size,
            6..=8 => self.bytes[usize::from(tag - 1)] += size,
            _ => unreachable!(),
        }
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn count(n: usize) -> io::Result<u32> {
    u32::try_from(n).map_err(|_| invalid("wire length exceeds u32"))
}

trait Wire: Write {
    fn byte(&mut self, n: u8) -> io::Result<()> {
        self.write_all(&[n])
    }
    fn u32(&mut self, n: u32) -> io::Result<()> {
        self.write_all(&n.to_le_bytes())
    }
    fn u64(&mut self, n: u64) -> io::Result<()> {
        self.write_all(&n.to_le_bytes())
    }
    fn bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.u32(count(bytes.len())?)?;
        self.write_all(bytes)
    }
    fn string(&mut self, value: &str) -> io::Result<()> {
        self.bytes(value.as_bytes())
    }
    fn pairs(&mut self, values: &[(String, String)]) -> io::Result<()> {
        self.u32(count(values.len())?)?;
        for (k, v) in values {
            self.string(k)?;
            self.string(v)?;
        }
        Ok(())
    }
    fn key(&mut self, key: &Key) -> io::Result<()> {
        self.u64(key.recording)?;
        self.u64(key.attempt)?;
        self.u64(key.submission)?;
        self.u32(key.ordinal)?;
        self.u64(key.address)
    }
}
impl<W: Write + ?Sized> Wire for W {}
#[derive(Default)]
struct Measure(u64);
impl Write for Measure {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| invalid("frame size overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
struct HashWriter<W> {
    writer: W,
    hash: Sha256,
}
impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.writer.write(bytes)?;
        self.hash.update(&bytes[..written]);
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Encoder writes to a caller-managed partial file. A failed write or reservation
/// poisons the encoder; callers may discard the partial and retain the last good file.
pub struct Encoder<W> {
    writer: HashWriter<W>,
    totals: Totals,
    blobs: HashSet<Digest>,
    poisoned: bool,
}
impl<W: Write> Encoder<W> {
    pub fn new(writer: W, header: &Header) -> io::Result<Self> {
        let write_header = |w: &mut dyn Write| {
            w.string(&header.capture_id)?;
            w.string(&header.trunk_revision)?;
            w.write_all(&header.exe_sha256)?;
            w.string(&header.reader_revision)?;
            w.u32(header.view)?;
            w.u64(header.rec_origin)?;
            w.u64(header.first_flip)?;
            w.u64(header.last_flip)?;
            w.u64(header.image_base)?;
            w.pairs(&header.tunes)?;
            w.u32(count(header.image_checks.len())?)?;
            for (rva, bytes) in &header.image_checks {
                w.u64(*rva)?;
                w.bytes(bytes)?;
            }
            w.pairs(&header.witness_options)
        };
        let mut measure = Measure::default();
        write_header(&mut measure)?;
        let mut this = Self {
            writer: HashWriter {
                writer,
                hash: Sha256::new(),
            },
            totals: Totals::default(),
            blobs: HashSet::new(),
            poisoned: false,
        };
        this.totals.bytes[0] = PREAMBLE.len() as u64;
        this.totals.bytes[8] = FOOTER;
        this.reserve(5 + measure.0)?;
        this.writer.write_all(PREAMBLE)?;
        this.measured_frame(1, measure.0, write_header)?;
        Ok(this)
    }
    pub fn totals(&self) -> &Totals {
        &self.totals
    }
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn ready(&self) -> io::Result<()> {
        if self.poisoned {
            Err(invalid("capture is poisoned"))
        } else {
            Ok(())
        }
    }
    fn reserve(&mut self, bytes: u64) -> io::Result<()> {
        self.ready()?;
        if bytes > CAP - self.totals.total_bytes() {
            self.poisoned = true;
            return Err(invalid("capture exceeds 256 MiB cap"));
        }
        Ok(())
    }
    fn measured_frame(
        &mut self,
        tag: u8,
        size: u64,
        body: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        let result = (|| {
            self.writer.byte(tag)?;
            self.writer
                .u32(u32::try_from(size).map_err(|_| invalid("frame size exceeds u32"))?)?;
            body(&mut self.writer)?;
            Ok(())
        })();
        if result.is_ok() {
            self.totals.add_frame(tag, 5 + size);
        } else {
            self.poisoned = true;
        }
        result
    }
    fn frame(
        &mut self,
        tag: u8,
        body: impl Fn(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        self.ready()?;
        let mut measure = Measure::default();
        if let Err(error) = body(&mut measure) {
            self.poisoned = true;
            return Err(error);
        }
        self.reserve(5 + measure.0)?;
        self.measured_frame(tag, measure.0, body)
    }
    /// Reserve the byte payload and reference together. The input is borrowed
    /// and remains unmodified. Repeated payloads only cost the reference.
    pub fn successful_read(
        &mut self,
        event_id: u64,
        address: u64,
        bytes: &[u8],
    ) -> io::Result<Digest> {
        self.ready()?;
        let read_size = 5 + 8 + 8 + 4 + 1 + 32;
        self.reserve(read_size)?;
        let digest = sha256(bytes);
        let new_blob = !self.blobs.contains(&digest);
        if new_blob {
            self.reserve(read_size + 37 + bytes.len() as u64)?;
            self.measured_frame(2, 32 + bytes.len() as u64, |w| {
                w.write_all(&digest)?;
                w.write_all(bytes)
            })?;
            self.blobs.insert(digest);
        }
        self.measured_frame(3, read_size - 5, |w| {
            w.u64(event_id)?;
            w.u64(address)?;
            w.u32(count(bytes.len())?)?;
            w.byte(0)?;
            w.write_all(&digest)
        })?;
        Ok(digest)
    }
    pub fn failed_read(
        &mut self,
        event_id: u64,
        address: u64,
        length: u32,
        failure: Failure,
        reason: &str,
    ) -> io::Result<()> {
        self.frame(3, |w| {
            if reason.is_empty() {
                return Err(invalid("missing failed read reason"));
            }
            w.u64(event_id)?;
            w.u64(address)?;
            w.u32(length)?;
            w.byte(failure as u8)?;
            w.string(reason)
        })
    }
    pub fn event(&mut self, event: &Event) -> io::Result<()> {
        self.frame(4, |w| {
            w.u64(event.id)?;
            w.u64(event.flip)?;
            w.u32(event.producer)?;
            w.u32(event.sequence)?;
            w.u64(event.walk)?;
            w.key(&event.key)?;
            w.byte(event.kind as u8)?;
            w.write_all(&event.payload)
        })
    }
    pub fn member(&mut self, member: &Member) -> io::Result<()> {
        self.frame(5, |w| {
            if member.transcription & !31 != 0 {
                return Err(invalid("invalid transcription mask"));
            }
            w.key(&member.key)?;
            w.u64(member.event_id)?;
            w.u32(member.transcription)
        })
    }
    pub fn witness(&mut self, evidence: &Evidence) -> io::Result<()> {
        self.evidence(6, evidence)
    }
    pub fn baseline(&mut self, evidence: &Evidence) -> io::Result<()> {
        self.evidence(7, evidence)
    }
    fn evidence(&mut self, tag: u8, value: &Evidence) -> io::Result<()> {
        self.frame(tag, |w| {
            w.key(&value.key)?;
            w.string(&value.field)?;
            w.byte(value.presence as u8)?;
            w.string(&value.reason)?;
            w.write_all(&value.value)
        })
    }
    pub fn row(&mut self, row: &Row) -> io::Result<()> {
        self.frame(8, |w| {
            w.string(&row.name)?;
            w.string(&row.identity)?;
            w.u32(count(row.columns.len())?)?;
            for (name, column) in &row.columns {
                w.string(name)?;
                match column {
                    Column::Unlabeled(n) => {
                        w.byte(0)?;
                        w.u64(*n)?;
                    }
                    Column::Count {
                        recomputed,
                        transcribed,
                    } => {
                        w.byte(1)?;
                        w.u64(*recomputed)?;
                        w.u64(*transcribed)?;
                    }
                    Column::Ratio {
                        recomputed_num,
                        transcribed_num,
                        recomputed_den,
                        transcribed_den,
                    } => {
                        w.byte(2)?;
                        for n in [
                            recomputed_num,
                            transcribed_num,
                            recomputed_den,
                            transcribed_den,
                        ] {
                            w.u64(*n)?;
                        }
                    }
                    Column::Text(s) => {
                        w.byte(3)?;
                        w.string(s)?;
                    }
                }
            }
            Ok(())
        })
    }
    pub fn finish(mut self, lost: u64) -> io::Result<(W, Totals, Digest)> {
        self.ready()?;
        self.totals.lost = lost;
        self.writer.byte(255)?;
        self.writer.u32((FOOTER - 5) as u32)?;
        for value in self
            .totals
            .records
            .into_iter()
            .chain([lost])
            .chain(self.totals.bytes)
        {
            self.writer.u64(value)?;
        }
        let digest = self.writer.hash.finish();
        self.writer.writer.write_all(&digest)?;
        self.writer.writer.flush()?;
        Ok((self.writer.writer, self.totals, digest))
    }
}

type Body<'a> = &'a [u8];
trait Parse<'a> {
    fn take_bytes(&mut self, amount: usize) -> io::Result<&'a [u8]>;
    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take_bytes(N)?.try_into().unwrap())
    }
    fn byte(&mut self) -> io::Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn read_bytes(&mut self) -> io::Result<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take_bytes(len)
    }
    fn string(&mut self) -> io::Result<String> {
        Ok(std::str::from_utf8(self.read_bytes()?)
            .map_err(|_| invalid("invalid UTF-8"))?
            .to_owned())
    }
    fn pairs(&mut self) -> io::Result<Vec<(String, String)>> {
        let len = self.u32()?;
        (0..len)
            .map(|_| Ok((self.string()?, self.string()?)))
            .collect()
    }
    fn key(&mut self) -> io::Result<Key> {
        Ok(Key {
            recording: self.u64()?,
            attempt: self.u64()?,
            submission: self.u64()?,
            ordinal: self.u32()?,
            address: self.u64()?,
        })
    }
}
impl<'a> Parse<'a> for Body<'a> {
    fn take_bytes(&mut self, amount: usize) -> io::Result<&'a [u8]> {
        if amount > self.len() {
            return Err(invalid("truncated frame body"));
        }
        let (head, remainder) = self.split_at(amount);
        *self = remainder;
        Ok(head)
    }
}

fn parse(tag: u8, data: &[u8]) -> io::Result<Record> {
    let mut body = data;
    let record = match tag {
        1 => Record::Header(Header {
            capture_id: body.string()?,
            trunk_revision: body.string()?,
            exe_sha256: body.array()?,
            reader_revision: body.string()?,
            view: body.u32()?,
            rec_origin: body.u64()?,
            first_flip: body.u64()?,
            last_flip: body.u64()?,
            image_base: body.u64()?,
            tunes: body.pairs()?,
            image_checks: (0..body.u32()?)
                .map(|_| Ok((body.u64()?, body.read_bytes()?.to_vec())))
                .collect::<io::Result<_>>()?,
            witness_options: body.pairs()?,
        }),
        3 => Record::Read(Observation {
            event_id: body.u64()?,
            address: body.u64()?,
            length: body.u32()?,
            outcome: match body.byte()? {
                0 => Outcome::Success(body.array()?),
                code => {
                    let failure = match code {
                        1 => Failure::Mapping,
                        2 => Failure::Generation,
                        3 => Failure::Armed,
                        4 => Failure::Held,
                        5 => Failure::Fault,
                        6 => Failure::Budget,
                        7 => Failure::Other,
                        _ => return Err(invalid("invalid failed read outcome")),
                    };
                    let reason = body.string()?;
                    if reason.is_empty() {
                        return Err(invalid("missing failed read reason"));
                    }
                    Outcome::Failed(failure, reason)
                }
            },
        }),
        4 => Record::Event(Event {
            id: body.u64()?,
            flip: body.u64()?,
            producer: body.u32()?,
            sequence: body.u32()?,
            walk: body.u64()?,
            key: body.key()?,
            kind: *EVENT_KINDS
                .get(usize::from(body.byte()?).wrapping_sub(1))
                .ok_or_else(|| invalid("unknown event kind"))?,
            payload: body.take_bytes(body.len())?.to_vec(),
        }),
        5 => {
            let member = Member {
                key: body.key()?,
                event_id: body.u64()?,
                transcription: body.u32()?,
            };
            if member.transcription & !31 != 0 {
                return Err(invalid("invalid transcription mask"));
            }
            Record::Member(member)
        }
        6 | 7 => {
            let evidence = Evidence {
                key: body.key()?,
                field: body.string()?,
                presence: match body.byte()? {
                    0 => Presence::Present,
                    1 => Presence::Missing,
                    2 => Presence::Absent,
                    3 => Presence::Inherited,
                    4 => Presence::Unconsumed,
                    5 => Presence::Dropped,
                    _ => return Err(invalid("invalid evidence presence")),
                },
                reason: body.string()?,
                value: body.take_bytes(body.len())?.to_vec(),
            };
            if tag == 6 {
                Record::Witness(evidence)
            } else {
                Record::Baseline(evidence)
            }
        }
        8 => Record::Row(Row {
            name: body.string()?,
            identity: body.string()?,
            columns: (0..body.u32()?)
                .map(|_| {
                    let name = body.string()?;
                    let value = match body.byte()? {
                        0 => Column::Unlabeled(body.u64()?),
                        1 => Column::Count {
                            recomputed: body.u64()?,
                            transcribed: body.u64()?,
                        },
                        2 => Column::Ratio {
                            recomputed_num: body.u64()?,
                            transcribed_num: body.u64()?,
                            recomputed_den: body.u64()?,
                            transcribed_den: body.u64()?,
                        },
                        3 => Column::Text(body.string()?),
                        _ => return Err(invalid("unknown row column kind")),
                    };
                    Ok((name, value))
                })
                .collect::<io::Result<_>>()?,
        }),
        _ => return Err(invalid("unknown frame tag")),
    };
    if !body.is_empty() {
        return Err(invalid("trailing bytes in frame"));
    }
    Ok(record)
}

/// Read one frame at a time, checking declared lengths against physical size
/// before allocating. Records passed to the visitor are provisional until this
/// function returns success. Use a buffered reader for files with small frames.
pub fn decode<R: Read + Seek>(
    mut reader: R,
    mut visit: impl FnMut(Record) -> io::Result<()>,
) -> io::Result<(Totals, Digest)> {
    let length = reader.seek(SeekFrom::End(0))?;
    if length > CAP {
        return Err(invalid("capture exceeds 256 MiB cap"));
    }
    if length < PREAMBLE.len() as u64 + FOOTER {
        return Err(invalid("truncated capture"));
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut preamble = [0; PREAMBLE.len()];
    reader.read_exact(&mut preamble)?;
    if &preamble != PREAMBLE {
        return Err(invalid("bad capture magic or schema"));
    }

    let mut hash = Sha256::new();
    hash.update(&preamble);
    let mut remaining = length - preamble.len() as u64;
    let mut totals = Totals::default();
    totals.bytes[0] = preamble.len() as u64;
    totals.bytes[8] = FOOTER;
    let mut blobs = HashMap::new();
    let mut frame = Vec::new();
    while remaining >= 5 {
        let mut prefix = [0; 5];
        reader.read_exact(&mut prefix)?;
        let tag = prefix[0];
        let size = u32::from_le_bytes(prefix[1..].try_into().unwrap());
        let framed = 5 + u64::from(size);
        hash.update(&prefix);
        if tag == 255 {
            if remaining != FOOTER || framed != FOOTER || totals.records[0] != 1 {
                return Err(invalid("invalid footer position, header count or size"));
            }
            let mut metadata = [0; FOOTER as usize - 37];
            reader.read_exact(&mut metadata)?;
            hash.update(&metadata);
            let mut body = metadata.as_slice();
            let mut claimed = Totals::default();
            for value in &mut claimed.records {
                *value = body.u64()?;
            }
            claimed.lost = body.u64()?;
            for value in &mut claimed.bytes {
                *value = body.u64()?;
            }
            totals.lost = claimed.lost;
            if totals != claimed || totals.total_bytes() != length {
                return Err(invalid("footer record counts or category totals mismatch"));
            }
            let mut checksum = [0; 32];
            reader.read_exact(&mut checksum)?;
            if checksum != hash.finish() {
                return Err(invalid("capture checksum mismatch"));
            }
            return Ok((totals, checksum));
        }
        if !(1..=8).contains(&tag) {
            return Err(invalid("unknown frame tag"));
        }
        if (tag == 1) != (totals.records[0] == 0) {
            return Err(invalid("invalid header position"));
        }
        if framed + FOOTER > remaining {
            return Err(invalid("truncated capture frame"));
        }
        let size = size as usize;
        if size > frame.len() {
            frame
                .try_reserve_exact(size - frame.len())
                .map_err(|_| invalid("cannot allocate capture frame"))?;
        }
        frame.resize(size, 0);
        reader.read_exact(&mut frame)?;
        hash.update(&frame);
        let record = if tag == 2 {
            let mut body = frame.as_slice();
            let digest = body.array()?;
            if sha256(body) != digest {
                return Err(invalid("blob hash mismatch"));
            }
            let length = body.len();
            if blobs.insert(digest, length as u32).is_some() {
                return Err(invalid("duplicate blob"));
            }
            frame.copy_within(32.., 0);
            frame.truncate(length);
            Record::Blob(digest, std::mem::take(&mut frame))
        } else {
            parse(tag, &frame)?
        };
        if let Record::Read(Observation {
            length,
            outcome: Outcome::Success(digest),
            ..
        }) = &record
        {
            if blobs.get(digest) != Some(length) {
                return Err(invalid("blob reference or length mismatch"));
            }
        }
        totals.add_frame(tag, framed);
        remaining -= framed;
        visit(record)?;
    }
    Err(invalid("missing capture footer"))
}

pub fn sha256(bytes: &[u8]) -> Digest {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finish()
}

// FIPS 180-4, SHA-256. The byte count includes pending input, but excludes padding.
struct Sha256 {
    state: [u32; 8],
    pending: [u8; 64],
    used: usize,
    length: u64,
}
impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            pending: [0; 64],
            used: 0,
            length: 0,
        }
    }
    fn update(&mut self, mut bytes: &[u8]) {
        self.length = self.length.wrapping_add(bytes.len() as u64);
        if self.used != 0 {
            let take = bytes.len().min(64 - self.used);
            self.pending[self.used..self.used + take].copy_from_slice(&bytes[..take]);
            self.used += take;
            if self.used < 64 {
                return;
            }
            Self::compress(&mut self.state, &self.pending);
            bytes = &bytes[take..];
        }
        let mut blocks = bytes.chunks_exact(64);
        for block in &mut blocks {
            Self::compress(&mut self.state, block.try_into().unwrap());
        }
        let tail = blocks.remainder();
        self.pending[..tail.len()].copy_from_slice(tail);
        self.used = tail.len();
    }
    fn finish(mut self) -> Digest {
        let length = self.length.wrapping_mul(8).to_be_bytes();
        let fill = if self.used < 56 {
            56 - self.used
        } else {
            120 - self.used
        };
        let mut padding = [0; 64];
        padding[0] = 128;
        self.update(&padding[..fill]);
        self.update(&length);
        let mut output = [0; 32];
        for (word, dst) in self.state.into_iter().zip(output.chunks_exact_mut(4)) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
        output
    }
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            [a, b, c, d, e, f, g, h] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (value, word) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *value = value.wrapping_add(word);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::{BufWriter, Cursor};

    fn header(view: u32) -> Header {
        Header {
            capture_id: format!("fixture-{view}"),
            trunk_revision: "f934aac7".into(),
            exe_sha256: [0x2a; 32],
            reader_revision: "fixture-reader".into(),
            view,
            rec_origin: 9,
            first_flip: 100,
            last_flip: 227,
            image_base: 0x140000000,
            tunes: vec![("packet".into(), "on".into())],
            image_checks: vec![
                (0x911eff, vec![0x48, 0x8b]),
                (0x237e124, vec![0, 0, 0x80, 0x3f]),
            ],
            witness_options: vec![("raw_viewport".into(), "on".into())],
        }
    }

    fn event(id: u64, key: Key, kind: EventKind, payload: Vec<u8>) -> Event {
        Event {
            id,
            flip: 101,
            producer: 2,
            sequence: (id + u64::from(id < 9)) as u32,
            walk: 40,
            key,
            kind,
            payload,
        }
    }

    fn words(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn fixture<W: Write>(
        writer: W,
        view: u32,
        transcribed: u64,
        lost: u64,
        unlabeled: bool,
    ) -> io::Result<(W, Totals, Digest)> {
        let mut capture = Encoder::new(writer, &header(view))?;
        let key = Key {
            recording: 10,
            attempt: 20,
            submission: 30,
            ordinal: 0,
            address: 0x1000,
        };
        let opening = [
            (EventKind::PoolSeed, words(&[2, 0, 40, 0])),
            (EventKind::ChunkEnter, words(&[0x1000, 0x1300])),
            (EventKind::MergedShare, words(&[0x1000, 0x1400])),
            (EventKind::GuardWords, words(&[1, 2, 3, 4])),
            (EventKind::Submission, words(&[1, 0x1000])),
            (EventKind::SealAttempt, words(&[0x3000, 0])),
            (EventKind::OldOperands, words(&[1, 2, 3, 4, 5, 0x4000])),
            (EventKind::Decision, words(&[5, 1])),
        ];
        for (idx, (kind, body)) in opening.into_iter().enumerate() {
            capture.event(&event(idx as u64 + 1, key, kind, body))?;
        }
        capture.successful_read(6, 0x3000, &[1, 2, 3, 4])?;
        capture.successful_read(7, 0x4000, &[1, 2, 3, 4])?;
        capture.successful_read(8, 0x3000, &[5, 6, 7, 8])?;
        capture.failed_read(8, 0x4000, 8, Failure::Fault, "transfer fault")?;
        for idx in 0..200u64 {
            let id = idx + 10;
            let key = Key {
                ordinal: idx as u32,
                address: 0x1000 + 4 * idx,
                ..key
            };
            capture.event(&event(id, key, EventKind::Member, Vec::new()))?;
            capture.member(&Member {
                key,
                event_id: id,
                transcription: if idx < transcribed { 5 } else { 0 },
            })?;
            let evidence = Evidence {
                key,
                field: "viewport".into(),
                presence: Presence::Present,
                reason: String::new(),
                value: (1000 + idx).to_le_bytes().to_vec(),
            };
            capture.witness(&evidence)?;
            capture.baseline(&evidence)?;
        }
        capture.event(&event(210, key, EventKind::Release, Vec::new()))?;
        let split = || Column::Count {
            recomputed: 200 - transcribed,
            transcribed,
        };
        let zero = || Column::Count {
            recomputed: 0,
            transcribed: 0,
        };
        for (name, identity, columns) in [
            (
                "PACKET",
                "",
                vec![(
                    "members",
                    if unlabeled {
                        Column::Unlabeled(200)
                    } else {
                        split()
                    },
                )],
            ),
            (
                "PACKET_FIELD",
                "viewport",
                vec![
                    ("equal", split()),
                    ("compared", split()),
                    ("different", zero()),
                    ("not_readable", zero()),
                ],
            ),
            (
                "PACKET_K2",
                "",
                vec![
                    ("budget_skipped", zero()),
                    ("protect_ticks", Column::Unlabeled(123)),
                ],
            ),
            (
                "PACKET_PART",
                "",
                vec![(
                    "parts",
                    Column::Count {
                        recomputed: 1,
                        transcribed: 0,
                    },
                )],
            ),
        ] {
            capture.row(&Row {
                name: name.into(),
                identity: identity.into(),
                columns: columns
                    .into_iter()
                    .map(|(name, value)| (name.into(), value))
                    .collect(),
            })?;
        }
        capture.finish(lost)
    }

    #[test]
    fn export_fixtures() -> io::Result<()> {
        let Some(dir) = std::env::var_os("WD_BENCH_FIXTURES") else {
            return Ok(());
        };
        let dir = std::path::PathBuf::from(dir);
        for (name, view, transcribed, lost, unlabeled) in [
            ("good-1.wdb", 1, 1, 0, false),
            ("good-6.wdb", 6, 1, 0, false),
            ("exact-1.wdb", 1, 2, 0, false),
            ("above-6.wdb", 6, 3, 0, false),
            ("lost-1.wdb", 1, 1, 1, false),
            ("unlabeled-1.wdb", 1, 1, 0, true),
        ] {
            fixture(
                BufWriter::new(File::create(dir.join(name))?),
                view,
                transcribed,
                lost,
                unlabeled,
            )?;
        }
        Ok(())
    }

    #[test]
    fn sha256_known_vectors() {
        for (bytes, expected) in [
            (
                &b""[..],
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                &b"abc"[..],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                &[b'a'; 1000][..],
                "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
            ),
        ] {
            let to_hex = |digest: Digest| {
                digest
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            };
            assert_eq!(to_hex(sha256(bytes)), expected);
            let mut chunked = Sha256::new();
            for chunk in bytes.chunks(7) {
                chunked.update(chunk);
            }
            assert_eq!(to_hex(chunked.finish()), expected);
        }
    }

    #[test]
    fn round_trip() -> io::Result<()> {
        for view in [1, 6] {
            let (bytes, expected_totals, expected_hash) = fixture(Vec::new(), view, 1, 0, false)?;
            let mut records = Vec::new();
            let (totals, hash) = decode(Cursor::new(&bytes), |record| {
                records.push(record);
                Ok(())
            })?;
            assert_eq!(totals, expected_totals);
            assert_eq!(totals.total_bytes(), bytes.len() as u64);
            assert_eq!(hash, expected_hash);
            assert_eq!(records.first(), Some(&Record::Header(header(view))));
            assert_eq!(totals.records, [1, 2, 4, 209, 200, 200, 200, 4]);
            assert_eq!(totals.bytes[1..3], [8, 74]);
            let reads: Vec<_> = records
                .iter()
                .filter_map(|record| match record {
                    Record::Read(read) => Some(read),
                    _ => None,
                })
                .collect();
            assert_eq!(reads[0].outcome, reads[1].outcome);
            assert_ne!(reads[0].address, reads[1].address);
            assert_eq!(reads[0].address, reads[2].address);
            assert_ne!(reads[0].outcome, reads[2].outcome);
            assert_eq!(
                reads[3].outcome,
                Outcome::Failed(Failure::Fault, "transfer fault".into())
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_corrupt_and_truncated() -> io::Result<()> {
        let (mut bytes, totals, _) = fixture(Vec::new(), 1, 1, 0, false)?;
        let truncated = &bytes[..bytes.len() - 1];
        assert!(decode(Cursor::new(truncated), |_| Ok(())).is_err());

        let blob_payload = totals.bytes[0] as usize + 37;
        // Events precede the first blob in the fixture.
        let mut first_blob = blob_payload - 37;
        while bytes[first_blob] != 2 {
            let body =
                u32::from_le_bytes(bytes[first_blob + 1..first_blob + 5].try_into().unwrap());
            first_blob += 5 + body as usize;
        }
        bytes[first_blob + 37] ^= 1;
        let error = decode(Cursor::new(bytes), |_| Ok(())).unwrap_err();
        assert_eq!(error.to_string(), "blob hash mismatch");
        Ok(())
    }

    #[test]
    fn rejects_physical_size_before_reading() {
        struct Oversized;
        impl Read for Oversized {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                panic!("oversized captures must be rejected before reading");
            }
        }
        impl Seek for Oversized {
            fn seek(&mut self, offset: SeekFrom) -> io::Result<u64> {
                assert_eq!(offset, SeekFrom::End(0));
                Ok(CAP + 1)
            }
        }
        let error = decode(Oversized, |_| Ok(())).unwrap_err();
        assert_eq!(error.to_string(), "capture exceeds 256 MiB cap");
    }

    #[test]
    fn cap_includes_metadata_and_footer() -> io::Result<()> {
        let mut exact = Encoder::new(Measure::default(), &header(1))?;
        // Reuse a small payload and an in-memory count sink. Exercise the full
        // write and checksum paths without creating a 256 MiB file.
        let mut large = event(
            1,
            Key {
                recording: 0,
                attempt: 0,
                submission: 0,
                ordinal: 0,
                address: 0,
            },
            EventKind::Setup,
            vec![0; 1024 * 1024],
        );
        let event_overhead = 74;
        while CAP - exact.totals().total_bytes() >= large.payload.len() as u64 + 2 * event_overhead
        {
            exact.event(&large)?;
        }
        let remaining = CAP - exact.totals().total_bytes();
        let mut oversized = Encoder {
            writer: HashWriter {
                writer: Measure(exact.writer.writer.0),
                hash: Sha256::new(),
            },
            totals: exact.totals().clone(),
            blobs: HashSet::new(),
            poisoned: false,
        };

        large
            .payload
            .resize((remaining - event_overhead + 1) as usize, 0);
        let before = oversized.writer.writer.0;
        assert_eq!(
            oversized.event(&large).unwrap_err().to_string(),
            "capture exceeds 256 MiB cap"
        );
        assert_eq!(oversized.writer.writer.0, before);
        assert!(oversized.is_poisoned());
        assert!(oversized.finish(0).is_err());

        large.payload.pop();
        exact.event(&large)?;
        let (written, totals, _) = exact.finish(0)?;
        assert_eq!(written.0, CAP);
        assert_eq!(totals.total_bytes(), CAP);
        assert_eq!(totals.bytes[8], FOOTER);

        let mut joint = Encoder::new(Measure::default(), &header(1))?;
        // Four payload bytes cost 41 bytes with the blob frame and index,
        // and the read costs 58. Leave one byte less than their combined cost.
        joint.totals.bytes[4] = CAP - joint.totals.total_bytes() - 98;
        let written = joint.writer.writer.0;
        assert!(joint.successful_read(1, 0, &[1, 2, 3, 4]).is_err());
        assert_eq!(joint.writer.writer.0, written);
        assert!(joint.blobs.is_empty());
        assert!(joint.is_poisoned());
        Ok(())
    }
}
