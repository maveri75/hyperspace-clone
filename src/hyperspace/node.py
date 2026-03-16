"""Simple TCP-based P2P node for distributed messaging."""

import asyncio
import json
import logging
from typing import Callable, Optional, Awaitable, List, Set
import uuid

logger = logging.getLogger(__name__)


class SimpleP2PNode:
    """
    Simple TCP-based P2P node with broadcast messaging.
    
    Not as sophisticated as libp2p but reliable for demos.
    """
    
    def __init__(
        self,
        port: int = 0,
        bootstrap_peers: Optional[List[str]] = None,
    ):
        self.port = port
        self.bootstrap_peers = bootstrap_peers or []
        self._server = None
        self._running = False
        self._subscriptions: dict = {}
        self._peers: Set[tuple] = set()  # (host, port)
        self._peer_id = f"Qm{uuid.uuid4().hex[:44]}"
        self._actual_port = 0
    
    async def start(self) -> None:
        """Start the TCP server."""
        self._server = await asyncio.start_server(
            self._handle_connection,
            "0.0.0.0",
            self.port,
        )
        self._actual_port = self._server.sockets[0].getsockname()[1]
        self._running = True
        
        # Connect to bootstrap peers
        for peer_addr in self.bootstrap_peers:
            try:
                # Parse peer address: /ip4/HOST/tcp/PORT/p2p/ID
                parts = peer_addr.split("/")
                host = parts[2]
                port = int(parts[4])
                await self._connect_to_peer(host, port)
                logger.info(f"Connected to bootstrap peer: {host}:{port}")
            except Exception as e:
                logger.warning(f"Failed to connect to {peer_addr}: {e}")
        
        logger.info(f"Node started on port {self._actual_port}")
    
    async def stop(self) -> None:
        """Stop the node."""
        self._running = False
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        logger.info("Node stopped")
    
    def is_running(self) -> bool:
        return self._running
    
    def get_peer_id(self) -> str:
        return self._peer_id
    
    def get_multiaddr(self) -> str:
        import socket
        hostname = socket.gethostname()
        try:
            ip = socket.gethostbyname(hostname)
        except:
            ip = "127.0.0.1"
        return f"/ip4/{ip}/tcp/{self._actual_port}/p2p/{self._peer_id}"
    
    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle incoming connection."""
        addr = writer.get_extra_info('peername')
        logger.debug(f"Connection from {addr}")
        
        try:
            while self._running:
                data = await reader.readline()
                if not data:
                    break
                
                try:
                    msg = json.loads(data.decode().strip())
                    topic = msg.get("topic")
                    payload = msg.get("payload", b"")
                    
                    if topic and topic in self._subscriptions:
                        for handler in self._subscriptions[topic]:
                            try:
                                if isinstance(payload, str):
                                    await handler(payload.encode())
                                else:
                                    await handler(json.dumps(payload).encode())
                            except Exception as e:
                                logger.error(f"Handler error: {e}")
                except json.JSONDecodeError:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()
    
    async def _connect_to_peer(self, host: str, port: int) -> None:
        """Connect to a peer."""
        try:
            reader, writer = await asyncio.open_connection(host, port)
            self._peers.add((host, port))
            # Keep connection for sending
            self._peer_writers = getattr(self, '_peer_writers', {})
            self._peer_writers[(host, port)] = writer
        except Exception as e:
            logger.warning(f"Failed to connect to {host}:{port}: {e}")
    
    async def subscribe(
        self,
        topic: str,
        handler: Callable[[bytes], Awaitable[None]],
    ) -> None:
        """Subscribe to a topic."""
        if topic not in self._subscriptions:
            self._subscriptions[topic] = []
        self._subscriptions[topic].append(handler)
        logger.info(f"Subscribed to topic: {topic}")
    
    async def publish(self, topic: str, data: bytes) -> None:
        """Publish a message to all connected peers."""
        msg = json.dumps({
            "topic": topic,
            "payload": data.decode() if isinstance(data, bytes) else data
        }) + "\n"
        
        # Broadcast to all connected peers
        for addr, writer in list(getattr(self, '_peer_writers', {}).items()):
            try:
                writer.write(msg.encode())
                await writer.drain()
            except Exception as e:
                logger.warning(f"Failed to send to {addr}: {e}")
        
        logger.debug(f"Published to {topic}: {len(data)} bytes")
    
    async def publish_message(self, topic: str, message) -> None:
        """Publish a NetworkMessage to a topic."""
        await self.publish(topic, message.to_json())


# Alias for compatibility
HyperspaceNode = SimpleP2PNode
