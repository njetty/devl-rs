//! Coordinator observer over the HTTP and WebSocket transports.
//!
//! Starts the mock backend on one `Coordinator` with a `CoordinatorObserver`
//! installed, binds both transports on loopback ports chosen by the OS, and
//! drives concurrent streams through them with the reference client. It then
//! shuts the server down and prints, as JSON lines, each stream's terminal
//! client event, every observer event, and a summary. Exits nonzero unless
//! every stream ends with `final` and every admitted stream is released.
//!
//! The observer only forwards events into a bounded channel, as the observer
//! contract requires (`docs/SERVER_CONTRACT.md`, Observation). Events carry
//! identifiers, counts, reasons, and durations; no audio or transcript text.
//! The mock backend's tokens are synthetic, so the timings describe the
//! coordinator and transports, not model cost.
//!
//! ```text
//! cargo run -p devl-server --example observer_log
//! cargo run -p devl-server --example observer_log -- --streams 4 --max-batch-size 4 --batch-wait-ms 5
//! ```

#[path = "support/client.rs"]
mod client;
#[path = "../src/bin/devl-server/models.rs"]
mod models;

use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TrySendError, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

use client::{Replay, Transport};
use devl_server::{
    BatchingConfig, Coordinator, CoordinatorHooks, EndReason, EventKind, HttpConfig, HttpServer,
    JobKind, JobOutcome, ObserverEvent, WsConfig, WsServer,
};
use serde_json::{Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "\
usage: observer_log [options] [audio.wav|audio.s16le]

  --streams <n>             streams per transport, run concurrently, default 2
  --transport <t>           http, ws, or both, default both
  --max-batch-size <n>      coordinator batch size, default 1 (scalar)
  --batch-wait-ms <ms>      draft collection delay with batching, default 0
  --workers <n>             inference workers, default 2
  --draft-cadence-ms <ms>   checkpoint draft cadence, default 1000
  --frame-ms <ms>           client audio frame length, default 500
  --channel <n>             observer channel capacity, default 4096

Without an audio file each stream sends 2.5 s of a constant synthetic signal.
";

/// Bounded wait for the remaining `StreamReleased` events after shutdown.
const DRAIN: Duration = Duration::from_secs(10);

struct Args {
    streams: usize,
    transports: Vec<Transport>,
    max_batch_size: usize,
    batch_wait_ms: u64,
    workers: usize,
    draft_cadence_ms: u64,
    frame_ms: usize,
    channel: usize,
    audio: Option<String>,
}

fn parse_args() -> Result<Option<Args>, Error> {
    let mut args = Args {
        streams: 2,
        transports: vec![Transport::Http, Transport::Ws],
        max_batch_size: 1,
        batch_wait_ms: 0,
        workers: 2,
        draft_cadence_ms: 1_000,
        frame_ms: 500,
        channel: 4_096,
        audio: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(None);
            }
            "--streams" => args.streams = value()?.parse()?,
            "--transport" => {
                args.transports = match value()?.as_str() {
                    "http" => vec![Transport::Http],
                    "ws" => vec![Transport::Ws],
                    "both" => vec![Transport::Http, Transport::Ws],
                    other => return Err(format!("unknown transport {other}").into()),
                }
            }
            "--max-batch-size" => args.max_batch_size = value()?.parse()?,
            "--batch-wait-ms" => args.batch_wait_ms = value()?.parse()?,
            "--workers" => args.workers = value()?.parse()?,
            "--draft-cadence-ms" => args.draft_cadence_ms = value()?.parse()?,
            "--frame-ms" => args.frame_ms = value()?.parse()?,
            "--channel" => args.channel = value()?.parse()?,
            other if other.starts_with('-') => return Err(format!("unknown option {other}").into()),
            other => {
                if args.audio.replace(other.to_owned()).is_some() {
                    return Err("at most one audio file".into());
                }
            }
        }
    }
    if args.streams == 0 || args.frame_ms == 0 || args.channel == 0 {
        return Err("--streams, --frame-ms, and --channel must be positive".into());
    }
    if args.draft_cadence_ms > u64::MAX / 16 {
        return Err("--draft-cadence-ms is too large".into());
    }
    Ok(Some(args))
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("observer_log: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("observer_log: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(args: &Args) -> Result<bool, Error> {
    let samples: Vec<i16> = match &args.audio {
        Some(path) => client::read_pcm_s16(path.as_ref())?,
        None => vec![1_000; 40_000],
    };

    // The observer forwards each event into a bounded channel and never
    // blocks: a full channel drops the event and counts it.
    let (tx, rx) = sync_channel::<ObserverEvent>(args.channel);
    let dropped = Arc::new(AtomicU64::new(0));
    let observer = {
        let dropped = Arc::clone(&dropped);
        move |event: &ObserverEvent| {
            if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) = tx.try_send(*event)
            {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    };

    let mut config = models::coordinator_config(
        models::MOCK_SESSION,
        None,
        args.workers,
        args.streams * args.transports.len(),
        args.draft_cadence_ms,
    );
    config.batching = BatchingConfig {
        max_batch_size: args.max_batch_size,
        draft_wait: Duration::from_millis(args.batch_wait_ms),
    };
    let origin = Instant::now();
    let coordinator = Arc::new(Coordinator::with_hooks(
        models::mock_backend(),
        models::mock_detokenize,
        config,
        CoordinatorHooks::new().observer(Arc::new(observer)),
    )?);
    let http = HttpServer::bind(
        "127.0.0.1:0",
        Arc::clone(&coordinator),
        HttpConfig::default(),
    )?;
    let ws = WsServer::bind("127.0.0.1:0", Arc::clone(&coordinator), WsConfig::default())?;

    let replay = Replay {
        frame_samples: args
            .frame_ms
            .checked_mul(16)
            .ok_or("--frame-ms is too large")?,
        ..Replay::default()
    };
    let samples = Arc::new(samples);
    let mut clients = Vec::new();
    for &transport in &args.transports {
        let addr = match transport {
            Transport::Http => http.local_addr().to_string(),
            Transport::Ws => ws.local_addr().to_string(),
        };
        for index in 0..args.streams {
            let (addr, samples, replay) = (addr.clone(), Arc::clone(&samples), replay.clone());
            clients.push(thread::spawn(move || {
                let outcome = client::run(transport, &addr, &samples, &replay);
                (transport, index, outcome)
            }));
        }
    }

    let mut finals = 0;
    for handle in clients {
        let (transport, index, outcome) = handle.join().map_err(|_| "client thread panicked")?;
        let transport = match transport {
            Transport::Http => "http",
            Transport::Ws => "ws",
        };
        let terminal = match &outcome {
            Ok(outcome) => outcome.terminal().cloned().unwrap_or(Value::Null),
            Err(e) => json!({ "client_error": e.to_string() }),
        };
        if terminal["type"] == "final" {
            finals += 1;
        }
        println!(
            "{}",
            json!({ "source": "client", "transport": transport, "index": index, "terminal": terminal })
        );
    }

    http.shutdown();
    ws.shutdown();
    coordinator.shutdown();

    let events = drain(&rx);
    let mut opened = 0;
    let mut released = 0;
    let mut jobs = [0u64; 2];
    let mut max_batch_jobs = 0;
    for event in &events {
        match event.kind {
            EventKind::StreamOpened => opened += 1,
            EventKind::StreamReleased { .. } => released += 1,
            EventKind::JobStarted {
                job, batch_jobs, ..
            } => {
                jobs[usize::from(job.kind == JobKind::Commit)] += 1;
                max_batch_jobs = max_batch_jobs.max(batch_jobs);
            }
            _ => {}
        }
        println!("{}", event_json(event, origin));
    }
    let expected = args.streams * args.transports.len();
    let dropped = dropped.load(Ordering::Relaxed);
    println!(
        "{}",
        json!({
            "source": "summary",
            "streams": expected,
            "finals": finals,
            "opened": opened,
            "released": released,
            "draft_jobs": jobs[0],
            "commit_jobs": jobs[1],
            "max_batch_jobs": max_batch_jobs,
            "max_batch_size": args.max_batch_size,
            "dropped_events": dropped,
        })
    );
    Ok(finals == expected && opened == expected && released == opened && dropped == 0)
}

/// Collect queued events until every opened stream is released or `DRAIN`
/// elapses.
fn drain(rx: &Receiver<ObserverEvent>) -> Vec<ObserverEvent> {
    let deadline = Instant::now() + DRAIN;
    let mut events = Vec::new();
    let (mut opened, mut released) = (0usize, 0usize);
    loop {
        let timeout = if opened > 0 && released == opened {
            Duration::ZERO
        } else {
            deadline.saturating_duration_since(Instant::now())
        };
        let Ok(event) = rx.recv_timeout(timeout) else {
            return events;
        };
        match event.kind {
            EventKind::StreamOpened => opened += 1,
            EventKind::StreamReleased { .. } => released += 1,
            _ => {}
        }
        events.push(event);
    }
}

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

fn event_json(event: &ObserverEvent, origin: Instant) -> Value {
    let mut v = json!({
        "source": "observer",
        "stream": event.stream.0,
        "t_us": micros(event.at.saturating_duration_since(origin)),
    });
    let fields = match event.kind {
        EventKind::StreamOpened => json!({ "event": "stream_opened" }),
        EventKind::CommitAccepted { automatic } => {
            json!({ "event": "commit_accepted", "automatic": automatic })
        }
        EventKind::JobStarted {
            job,
            queued,
            batch_jobs,
        } => json!({
            "event": "job_started",
            "job": job_kind(job.kind),
            "seq": job.seq,
            "queued_us": micros(queued),
            "batch_jobs": batch_jobs,
        }),
        EventKind::JobFinished {
            job,
            outcome,
            elapsed,
        } => json!({
            "event": "job_finished",
            "job": job_kind(job.kind),
            "seq": job.seq,
            "outcome": outcome_name(outcome),
            "elapsed_us": micros(elapsed),
        }),
        EventKind::PartialQueued {
            revision,
            audio_samples,
        } => json!({
            "event": "partial_queued",
            "revision": revision,
            "audio_samples": audio_samples,
        }),
        EventKind::StreamEnded { reason, open_for } => json!({
            "event": "stream_ended",
            "reason": reason_name(reason),
            "open_for_us": micros(open_for),
        }),
        EventKind::StreamReleased { since_end } => json!({
            "event": "stream_released",
            "since_end_us": micros(since_end),
        }),
        other => json!({ "event": format!("{other:?}") }),
    };
    if let (Value::Object(v), Value::Object(fields)) = (&mut v, fields) {
        v.extend(fields);
    }
    v
}

fn job_kind(kind: JobKind) -> &'static str {
    match kind {
        JobKind::Draft => "draft",
        JobKind::Commit => "commit",
    }
}

fn outcome_name(outcome: JobOutcome) -> String {
    match outcome {
        JobOutcome::Completed => "completed".into(),
        JobOutcome::Preempted => "preempted".into(),
        JobOutcome::Cancelled => "cancelled".into(),
        JobOutcome::Failed => "failed".into(),
        JobOutcome::Panicked => "panicked".into(),
        other => format!("{other:?}"),
    }
}

fn reason_name(reason: EndReason) -> String {
    match reason {
        EndReason::Final => "final".into(),
        EndReason::Cancelled => "cancelled".into(),
        EndReason::Closed => "closed".into(),
        EndReason::Disconnected => "disconnected".into(),
        EndReason::Failed(code) => format!("failed:{code:?}"),
        EndReason::Shutdown => "shutdown".into(),
        other => format!("{other:?}"),
    }
}
