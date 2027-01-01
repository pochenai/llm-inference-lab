//! Lightweight length-prefixed JSON TCP transport for multi-process PD serving.
//!
//! Carries control messages (`RunnerCommand`, `RunnerReply`, `PdControlToDecode`,
//! `PdControlToPrefill`) only. Bulk KV/DeltaNet state bytes move directly between
//! Prefill and Decode processes over `TransferBackend` (e.g. Mooncake TCP) and
//! never pass through the Router.

use std::{collections::HashMap, net::SocketAddr};

use futures::{stream, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use tokio_util::sync::CancellationToken;

use super::{PdControlToDecode, PdControlToPrefill, WorkerRole};
use crate::{
    error::EngineError,
    runner::{
        kv_pool::KVPoolError,
        transfer::{ReceiveDescriptor, TransferId, TransferManifest},
    },
    scheduler::{
        CacheNamespace, Destination, DestinationId, ForwardEvent, Forwarding, RequestForwarder,
    },
    types::{
        LLMResponse, RequestId, RunnerCommand, RunnerReply, SamplingConfig, SessionId,
        SessionRequest,
    },
};

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Handshake metadata exchanged when a Prefill process connects to a Decode process.
/// Allows independent CLI startup without duplicating peer layout flags.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdPeerInfo {
    pub tp_size: usize,
    pub attention_tp_size: usize,
    pub ep_size: usize,
    pub dtype: String,
    pub namespace: CacheNamespace,
}

#[derive(Debug, Serialize, Deserialize)]
enum DecodeHello {
    Prefill(PdPeerInfo),
    Router,
}

#[derive(Debug, Serialize, Deserialize)]
enum DecodeHelloAck {
    Ok(PdPeerInfo),
    Rejected(String),
}

#[derive(Debug, Serialize, Deserialize)]
enum WireError {
    InvalidInput(String),
    CapacityExhausted(String),
    ChannelClosed,
    Internal(String),
}

impl From<EngineError> for WireError {
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::InvalidInput(msg) => Self::InvalidInput(msg),
            EngineError::KVPool(KVPoolError::CapacityExhausted(msg)) => {
                Self::CapacityExhausted(msg)
            }
            EngineError::ChannelClosed => Self::ChannelClosed,
            other => Self::Internal(other.to_string()),
        }
    }
}

impl From<WireError> for EngineError {
    fn from(err: WireError) -> Self {
        match err {
            WireError::InvalidInput(msg) => Self::InvalidInput(msg),
            WireError::CapacityExhausted(msg) => Self::KVPool(KVPoolError::CapacityExhausted(msg)),
            WireError::ChannelClosed => Self::ChannelClosed,
            WireError::Internal(msg) => Self::Internal(msg),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct WireRequest {
    request_id: RequestId,
    session_id: Option<SessionId>,
    input: String,
    sampling: Option<SamplingConfig>,
}

#[derive(Debug, Serialize, Deserialize)]
enum WireCommand {
    Execute(Vec<WireRequest>),
}

#[derive(Debug, Serialize, Deserialize)]
enum WireReply {
    Delta {
        request_id: RequestId,
        output: String,
    },
    Finished {
        request_id: RequestId,
        generated_tokens: usize,
        error: Option<WireError>,
    },
}

impl From<RunnerReply> for WireReply {
    fn from(reply: RunnerReply) -> Self {
        match reply {
            RunnerReply::Delta(resp) => Self::Delta {
                request_id: resp.request_id,
                output: resp.output,
            },
            RunnerReply::Finished {
                request_id,
                generated_tokens,
                result,
            } => Self::Finished {
                request_id,
                generated_tokens,
                error: result.err().map(WireError::from),
            },
        }
    }
}

impl From<WireReply> for RunnerReply {
    fn from(reply: WireReply) -> Self {
        match reply {
            WireReply::Delta { request_id, output } => {
                Self::Delta(LLMResponse { request_id, output })
            }
            WireReply::Finished {
                request_id,
                generated_tokens,
                error,
            } => Self::Finished {
                request_id,
                generated_tokens,
                result: match error {
                    None => Ok(()),
                    Some(err) => Err(err.into()),
                },
            },
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum WireControlToDecode {
    HandoffOffer {
        request_id: RequestId,
        transfer: TransferId,
        namespace: CacheNamespace,
        manifest: TransferManifest,
        prompt_tokens: Vec<u32>,
        first_token: u32,
        sampling: SamplingConfig,
    },
    HandoffAbort {
        transfer: TransferId,
        reason: String,
    },
}

impl From<PdControlToDecode> for WireControlToDecode {
    fn from(msg: PdControlToDecode) -> Self {
        match msg {
            PdControlToDecode::HandoffOffer {
                request_id,
                transfer,
                namespace,
                manifest,
                prompt_tokens,
                first_token,
                sampling,
            } => Self::HandoffOffer {
                request_id,
                transfer,
                namespace,
                manifest,
                prompt_tokens,
                first_token,
                sampling,
            },
            PdControlToDecode::HandoffAbort { transfer, reason } => {
                Self::HandoffAbort { transfer, reason }
            }
        }
    }
}

impl From<WireControlToDecode> for PdControlToDecode {
    fn from(msg: WireControlToDecode) -> Self {
        match msg {
            WireControlToDecode::HandoffOffer {
                request_id,
                transfer,
                namespace,
                manifest,
                prompt_tokens,
                first_token,
                sampling,
            } => Self::HandoffOffer {
                request_id,
                transfer,
                namespace,
                manifest,
                prompt_tokens,
                first_token,
                sampling,
            },
            WireControlToDecode::HandoffAbort { transfer, reason } => {
                Self::HandoffAbort { transfer, reason }
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum WireControlToPrefill {
    HandoffAccepted {
        transfer: TransferId,
        descriptor: ReceiveDescriptor,
    },
    HandoffRejected {
        transfer: TransferId,
        error: WireError,
    },
}

impl From<PdControlToPrefill> for WireControlToPrefill {
    fn from(msg: PdControlToPrefill) -> Self {
        match msg {
            PdControlToPrefill::HandoffAccepted {
                transfer,
                descriptor,
            } => Self::HandoffAccepted {
                transfer,
                descriptor,
            },
            PdControlToPrefill::HandoffRejected { transfer, error } => Self::HandoffRejected {
                transfer,
                error: error.into(),
            },
        }
    }
}

impl From<WireControlToPrefill> for PdControlToPrefill {
    fn from(msg: WireControlToPrefill) -> Self {
        match msg {
            WireControlToPrefill::HandoffAccepted {
                transfer,
                descriptor,
            } => Self::HandoffAccepted {
                transfer,
                descriptor,
            },
            WireControlToPrefill::HandoffRejected { transfer, error } => Self::HandoffRejected {
                transfer,
                error: error.into(),
            },
        }
    }
}

async fn write_frame<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &mut W,
    value: &T,
) -> Result<(), EngineError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| EngineError::Internal(format!("tcp encode error: {e}")))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(EngineError::InvalidInput(format!(
            "tcp frame exceeds {} bytes",
            MAX_FRAME_BYTES
        )));
    }
    let len = (bytes.len() as u32).to_be_bytes();
    writer
        .write_all(&len)
        .await
        .map_err(|_| EngineError::ChannelClosed)?;
    writer
        .write_all(&bytes)
        .await
        .map_err(|_| EngineError::ChannelClosed)?;
    writer.flush().await.map_err(|_| EngineError::ChannelClosed)
}

async fn read_frame<R: AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
) -> Result<Option<T>, EngineError> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(_) => return Err(EngineError::ChannelClosed),
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(EngineError::InvalidInput(format!(
            "invalid tcp frame length {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .await
        .map_err(|_| EngineError::ChannelClosed)?;
    let value = serde_json::from_slice(&buf)
        .map_err(|e| EngineError::Internal(format!("tcp decode error: {e}")))?;
    Ok(Some(value))
}

/// Channels owned by a `DecodeRunner` backed by `TcpDecodeServer`.
pub struct TcpDecodeChannels {
    pub local_addr: SocketAddr,
    pub control_rx: mpsc::UnboundedReceiver<PdControlToDecode>,
    pub control_tx: mpsc::UnboundedSender<PdControlToPrefill>,
    pub reply_tx: mpsc::UnboundedSender<RunnerReply>,
    pub task: tokio::task::JoinHandle<()>,
}

/// TCP server for a Decode process. Accepts both Prefill control connections
/// (`DecodeHello::Prefill`) and Router reply-stream connections (`DecodeHello::Router`)
/// on a single listening port.
pub struct TcpDecodeServer;

impl TcpDecodeServer {
    pub async fn bind(
        listen_addr: SocketAddr,
        local_info: PdPeerInfo,
        cancel: CancellationToken,
    ) -> Result<TcpDecodeChannels, EngineError> {
        let listener = TcpListener::bind(listen_addr)
            .await
            .map_err(|e| EngineError::Internal(format!("decode tcp bind {listen_addr}: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| EngineError::Internal(format!("decode local_addr: {e}")))?;

        let (p2d_tx, p2d_rx) = mpsc::unbounded_channel::<PdControlToDecode>();
        let (d2p_tx, mut d2p_rx) = mpsc::unbounded_channel::<PdControlToPrefill>();
        let (reply_tx, mut reply_rx) = mpsc::unbounded_channel::<RunnerReply>();

        let (router_writer_tx, mut router_writer_rx) =
            mpsc::unbounded_channel::<mpsc::UnboundedSender<WireReply>>();
        let (prefill_writer_tx, mut prefill_writer_rx) =
            mpsc::unbounded_channel::<mpsc::UnboundedSender<WireControlToPrefill>>();

        // Router reply dispatcher: forwards D's RunnerReply directly to the active Router TCP peer.
        let reply_cancel = cancel.clone();
        tokio::spawn(async move {
            let mut active_writer: Option<mpsc::UnboundedSender<WireReply>> = None;
            let mut buffered = Vec::new();
            loop {
                tokio::select! {
                    _ = reply_cancel.cancelled() => break,
                    maybe_writer = router_writer_rx.recv() => match maybe_writer {
                        Some(w) => {
                            for msg in buffered.drain(..) {
                                let _ = w.send(msg);
                            }
                            active_writer = Some(w);
                        }
                        None => break,
                    },
                    maybe_reply = reply_rx.recv() => match maybe_reply {
                        Some(reply) => {
                            let wire = WireReply::from(reply);
                            if let Some(w) = &active_writer {
                                if w.send(wire).is_err() {
                                    active_writer = None;
                                }
                            } else {
                                buffered.push(wire);
                            }
                        }
                        None => break,
                    }
                }
            }
        });

        // Prefill control reply dispatcher: forwards HandoffAccepted/Rejected to the active Prefill TCP peer.
        let ctrl_cancel = cancel.clone();
        tokio::spawn(async move {
            let mut active_writer: Option<mpsc::UnboundedSender<WireControlToPrefill>> = None;
            loop {
                tokio::select! {
                    _ = ctrl_cancel.cancelled() => break,
                    maybe_writer = prefill_writer_rx.recv() => match maybe_writer {
                        Some(w) => active_writer = Some(w),
                        None => break,
                    },
                    maybe_msg = d2p_rx.recv() => match maybe_msg {
                        Some(msg) => {
                            if let Some(w) = &active_writer {
                                if w.send(WireControlToPrefill::from(msg)).is_err() {
                                    active_writer = None;
                                }
                            }
                        }
                        None => break,
                    }
                }
            }
        });

        let task = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = cancel.cancelled() => break,
                    res = listener.accept() => res,
                };
                let Ok((mut stream, _)) = accepted else {
                    break;
                };
                let _ = stream.set_nodelay(true);
                let p2d_tx = p2d_tx.clone();
                let router_writer_tx = router_writer_tx.clone();
                let prefill_writer_tx = prefill_writer_tx.clone();
                let local_info = local_info.clone();
                let conn_cancel = cancel.clone();
                tokio::spawn(async move {
                    let Ok(Some(hello)) = read_frame::<_, DecodeHello>(&mut stream).await else {
                        return;
                    };
                    match hello {
                        DecodeHello::Prefill(peer) => {
                            if peer.dtype != local_info.dtype
                                || peer.namespace != local_info.namespace
                            {
                                let msg = format!(
                                    "incompatible PD peer: prefill dtype={} ns={:?}, decode dtype={} ns={:?}",
                                    peer.dtype, peer.namespace, local_info.dtype, local_info.namespace
                                );
                                let _ =
                                    write_frame(&mut stream, &DecodeHelloAck::Rejected(msg)).await;
                                return;
                            }
                            if write_frame(&mut stream, &DecodeHelloAck::Ok(local_info))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            let (mut reader, mut writer) = stream.into_split();
                            let (tx, mut rx) = mpsc::unbounded_channel::<WireControlToPrefill>();
                            let _ = prefill_writer_tx.send(tx);
                            let write_cancel = conn_cancel.clone();
                            let write_task = tokio::spawn(async move {
                                loop {
                                    tokio::select! {
                                        _ = write_cancel.cancelled() => break,
                                        msg = rx.recv() => match msg {
                                            Some(msg) => {
                                                if write_frame(&mut writer, &msg).await.is_err() {
                                                    break;
                                                }
                                            }
                                            None => break,
                                        }
                                    }
                                }
                            });
                            loop {
                                let frame = tokio::select! {
                                    _ = conn_cancel.cancelled() => break,
                                    res = read_frame::<_, WireControlToDecode>(&mut reader) => res,
                                };
                                match frame {
                                    Ok(Some(msg)) => {
                                        if p2d_tx.send(msg.into()).is_err() {
                                            break;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                            write_task.abort();
                        }
                        DecodeHello::Router => {
                            let (_reader, mut writer) = stream.into_split();
                            let (tx, mut rx) = mpsc::unbounded_channel::<WireReply>();
                            let _ = router_writer_tx.send(tx);
                            loop {
                                tokio::select! {
                                    _ = conn_cancel.cancelled() => break,
                                    msg = rx.recv() => match msg {
                                        Some(msg) => {
                                            if write_frame(&mut writer, &msg).await.is_err() {
                                                break;
                                            }
                                        }
                                        None => break,
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        Ok(TcpDecodeChannels {
            local_addr,
            control_rx: p2d_rx,
            control_tx: d2p_tx,
            reply_tx,
            task,
        })
    }
}

/// Channels owned by a `PrefillRunner` backed by `TcpPrefillServer`.
pub struct TcpPrefillChannels {
    pub local_addr: SocketAddr,
    pub decode_peer: PdPeerInfo,
    pub command_rx: mpsc::UnboundedReceiver<RunnerCommand>,
    pub reply_tx: mpsc::UnboundedSender<RunnerReply>,
    pub control_tx: mpsc::UnboundedSender<PdControlToDecode>,
    pub control_rx: mpsc::UnboundedReceiver<PdControlToPrefill>,
    pub task: tokio::task::JoinHandle<()>,
}

/// TCP server/bridge for a Prefill process:
/// - Connects to `decode_addr` (`DecodeHello::Prefill`) for PD control handoff.
/// - Listens on `listen_addr` for Router connections (`RunnerCommand` ingress +
///   P's early `RunnerReply` error/zero-budget responses).
pub struct TcpPrefillServer;

impl TcpPrefillServer {
    pub async fn bind_and_connect(
        listen_addr: SocketAddr,
        decode_addr: SocketAddr,
        local_info: PdPeerInfo,
        cancel: CancellationToken,
    ) -> Result<TcpPrefillChannels, EngineError> {
        let mut decode_stream = TcpStream::connect(decode_addr).await.map_err(|e| {
            EngineError::Internal(format!("prefill connect decode {decode_addr}: {e}"))
        })?;
        let _ = decode_stream.set_nodelay(true);
        write_frame(&mut decode_stream, &DecodeHello::Prefill(local_info)).await?;
        let decode_peer = match read_frame::<_, DecodeHelloAck>(&mut decode_stream).await? {
            Some(DecodeHelloAck::Ok(peer)) => peer,
            Some(DecodeHelloAck::Rejected(reason)) => {
                return Err(EngineError::InvalidInput(reason))
            }
            None => return Err(EngineError::ChannelClosed),
        };

        let listener = TcpListener::bind(listen_addr)
            .await
            .map_err(|e| EngineError::Internal(format!("prefill tcp bind {listen_addr}: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| EngineError::Internal(format!("prefill local_addr: {e}")))?;

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<RunnerCommand>();
        let (reply_tx, mut reply_rx) = mpsc::unbounded_channel::<RunnerReply>();
        let (p2d_tx, mut p2d_rx) = mpsc::unbounded_channel::<PdControlToDecode>();
        let (d2p_tx, d2p_rx) = mpsc::unbounded_channel::<PdControlToPrefill>();

        // Bridge Prefill <-> Decode control TCP stream.
        let (mut d_reader, mut d_writer) = decode_stream.into_split();
        let d_cancel = cancel.clone();
        tokio::spawn(async move {
            let write_cancel = d_cancel.clone();
            let write_task = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = write_cancel.cancelled() => break,
                        msg = p2d_rx.recv() => match msg {
                            Some(msg) => {
                                let wire = WireControlToDecode::from(msg);
                                if write_frame(&mut d_writer, &wire).await.is_err() {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                }
            });
            loop {
                let frame = tokio::select! {
                    _ = d_cancel.cancelled() => break,
                    res = read_frame::<_, WireControlToPrefill>(&mut d_reader) => res,
                };
                match frame {
                    Ok(Some(msg)) => {
                        if d2p_tx.send(msg.into()).is_err() {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            write_task.abort();
            drop(d2p_tx);
        });

        let (router_writer_tx, mut router_writer_rx) =
            mpsc::unbounded_channel::<mpsc::UnboundedSender<WireReply>>();

        let reply_cancel = cancel.clone();
        tokio::spawn(async move {
            let mut active_writer: Option<mpsc::UnboundedSender<WireReply>> = None;
            loop {
                tokio::select! {
                    _ = reply_cancel.cancelled() => break,
                    maybe_writer = router_writer_rx.recv() => match maybe_writer {
                        Some(w) => active_writer = Some(w),
                        None => break,
                    },
                    maybe_reply = reply_rx.recv() => match maybe_reply {
                        Some(reply) => {
                            if let Some(w) = &active_writer {
                                if w.send(WireReply::from(reply)).is_err() {
                                    active_writer = None;
                                }
                            }
                        }
                        None => break,
                    }
                }
            }
        });

        let task = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = cancel.cancelled() => break,
                    res = listener.accept() => res,
                };
                let Ok((stream, _)) = accepted else {
                    break;
                };
                let _ = stream.set_nodelay(true);
                let (mut reader, mut writer) = stream.into_split();
                let (tx, mut rx) = mpsc::unbounded_channel::<WireReply>();
                let _ = router_writer_tx.send(tx);
                let cmd_tx = cmd_tx.clone();
                let conn_cancel = cancel.clone();
                tokio::spawn(async move {
                    let write_cancel = conn_cancel.clone();
                    let write_task = tokio::spawn(async move {
                        loop {
                            tokio::select! {
                                _ = write_cancel.cancelled() => break,
                                msg = rx.recv() => match msg {
                                    Some(msg) => {
                                        if write_frame(&mut writer, &msg).await.is_err() {
                                            break;
                                        }
                                    }
                                    None => break,
                                }
                            }
                        }
                    });
                    loop {
                        let frame = tokio::select! {
                            _ = conn_cancel.cancelled() => break,
                            res = read_frame::<_, WireCommand>(&mut reader) => res,
                        };
                        match frame {
                            Ok(Some(WireCommand::Execute(batch))) => {
                                let batch = batch
                                    .into_iter()
                                    .map(|r| {
                                        let mut req = SessionRequest::new(r.session_id, r.input)
                                            .with_request_id(r.request_id);
                                        req.sampling = r.sampling;
                                        req
                                    })
                                    .collect();
                                if cmd_tx.send(RunnerCommand::Execute(batch)).is_err() {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    write_task.abort();
                });
            }
        });

        Ok(TcpPrefillChannels {
            local_addr,
            decode_peer,
            command_rx: cmd_rx,
            reply_tx,
            control_tx: p2d_tx,
            control_rx: d2p_rx,
            task,
        })
    }
}

/// `RequestForwarder` connecting a Router (`Scheduler`) to a remote Prefill+Decode
/// pair over TCP. Commands go to Prefill; replies arrive directly from Decode (and
/// early Prefill validation/zero-budget replies from Prefill).
pub struct TcpPdForwarder {
    endpoints: HashMap<DestinationId, mpsc::UnboundedSender<WireCommand>>,
}

impl TcpPdForwarder {
    pub async fn connect_pair(
        destination: DestinationId,
        namespace: CacheNamespace,
        prefill_addr: SocketAddr,
        decode_addr: SocketAddr,
        cancel: CancellationToken,
    ) -> Result<Forwarding<Self>, EngineError> {
        let p_stream = TcpStream::connect(prefill_addr).await.map_err(|e| {
            EngineError::Internal(format!("router connect prefill {prefill_addr}: {e}"))
        })?;
        let _ = p_stream.set_nodelay(true);

        let mut d_stream = TcpStream::connect(decode_addr).await.map_err(|e| {
            EngineError::Internal(format!("router connect decode {decode_addr}: {e}"))
        })?;
        let _ = d_stream.set_nodelay(true);
        write_frame(&mut d_stream, &DecodeHello::Router).await?;

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WireCommand>();
        let (event_tx, event_rx) = mpsc::unbounded_channel::<ForwardEvent>();

        let (mut p_reader, mut p_writer) = p_stream.into_split();
        let (mut d_reader, _d_writer) = d_stream.into_split();

        let conn_cancel = cancel.clone();
        tokio::spawn(async move {
            let p_write_cancel = conn_cancel.clone();
            let p_write = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = p_write_cancel.cancelled() => break,
                        cmd = cmd_rx.recv() => match cmd {
                            Some(cmd) => {
                                if write_frame(&mut p_writer, &cmd).await.is_err() {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                }
            });

            loop {
                tokio::select! {
                    _ = conn_cancel.cancelled() => break,
                    p_res = read_frame::<_, WireReply>(&mut p_reader) => match p_res {
                        Ok(Some(reply)) => {
                            if event_tx.send(ForwardEvent::Reply { destination, reply: reply.into() }).is_err() {
                                break;
                            }
                        }
                        _ => break,
                    },
                    d_res = read_frame::<_, WireReply>(&mut d_reader) => match d_res {
                        Ok(Some(reply)) => {
                            if event_tx.send(ForwardEvent::Reply { destination, reply: reply.into() }).is_err() {
                                break;
                            }
                        }
                        _ => break,
                    },
                }
            }
            p_write.abort();
            let _ = event_tx.send(ForwardEvent::Disconnected(destination));
        });

        let mut endpoints = HashMap::new();
        endpoints.insert(destination, cmd_tx);
        let events = stream::unfold(event_rx, |mut rx| async move {
            rx.recv().await.map(|ev| (ev, rx))
        });

        Ok(Forwarding::new(
            Self { endpoints },
            vec![Destination::new(destination, namespace).with_role(WorkerRole::Prefill)],
            events.boxed(),
        ))
    }
}

impl RequestForwarder for TcpPdForwarder {
    fn forward(
        &self,
        destination: DestinationId,
        command: RunnerCommand,
    ) -> Result<(), EngineError> {
        let tx = self
            .endpoints
            .get(&destination)
            .ok_or(EngineError::ChannelClosed)?;
        match command {
            RunnerCommand::Execute(batch) => {
                let wire = WireCommand::Execute(
                    batch
                        .into_iter()
                        .map(|req| WireRequest {
                            request_id: req.assigned_request_id(),
                            session_id: req.session_id,
                            input: req.input,
                            sampling: req.sampling,
                        })
                        .collect(),
                );
                tx.send(wire).map_err(|_| EngineError::ChannelClosed)
            }
            RunnerCommand::CancelRequest { .. } => Ok(()),
            RunnerCommand::OpenSession { reply, .. }
            | RunnerCommand::CloseSession { reply, .. } => {
                let _ = reply.send(Err(EngineError::InvalidInput(
                    "PD TCP forwarder serves stateless requests only".into(),
                )));
                Ok(())
            }
        }
    }
}
