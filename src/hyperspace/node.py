"""libp2p node with GossipSub for P2P messaging."""

import asyncio
import logging
from typing import Callable, Optional, Awaitable, List

from libp2p import new_host
from libp2p.pubsub.gossipsub import GossipSub, Pubsub
from libp2p.peer.peerinfo import info_from_p2p_addr
from multiaddr import Multiaddr

from hyperspace.protocol import NetworkMessage

logger = logging.getLogger(__name__)


class HyperspaceNode:
    """
    A libp2p node with GossipSub for distributed messaging.
    
    Usage:
        node = HyperspaceNode(port=4001)
        await node.start()
        await node.subscribe("topic", handler)
        await node.publish("topic", message)
        await node.stop()
    """
    
    def __init__(
        self,
        port: int = 0,
        bootstrap_peers: Optional[List[str]] = None,
    ):
        """
        Initialize the node.
        
        Args:
            port: Port to listen on (0 = random)
            bootstrap_peers: List of bootstrap peer multiaddrs
        """
        self.port = port
        self.bootstrap_peers = bootstrap_peers or []
        self._host = None
        self._pubsub: Optional[Pubsub] = None
        self._gossipsub: Optional[GossipSub] = None
        self._running = False
        self._subscriptions: dict = {}
    
    async def start(self) -> None:
        """Start the libp2p node."""
        # Create libp2p host
        self._host = new_host()
        
        # Start listening
        listen_addr = f"/ip4/0.0.0.0/tcp/{self.port}"
        await self._host.get_network().listen(listen_addr)
        
        # Setup GossipSub
        self._gossipsub = GossipSub(
            "hyperspace-gossip/1.0.0",
            self._host,
            degree=6,
            degree_low=4,
            degree_high=12,
        )
        self._pubsub = Pubsub(self._host, self._gossipsub)
        
        # Connect to bootstrap peers
        for peer_addr in self.bootstrap_peers:
            try:
                maddr = Multiaddr(peer_addr)
                peer_info = info_from_p2p_addr(maddr)
                await self._host.connect(peer_info)
                logger.info(f"Connected to bootstrap peer: {peer_addr}")
            except Exception as e:
                logger.warning(f"Failed to connect to {peer_addr}: {e}")
        
        self._running = True
        logger.info(f"Node started on port {self.port}")
    
    async def stop(self) -> None:
        """Stop the node."""
        if self._host:
            await self._host.close()
        self._running = False
        logger.info("Node stopped")
    
    def is_running(self) -> bool:
        """Check if node is running."""
        return self._running
    
    def get_peer_id(self) -> Optional[str]:
        """Get this node's peer ID."""
        if self._host:
            return str(self._host.get_id())
        return None
    
    def get_multiaddr(self) -> Optional[str]:
        """Get this node's multiaddr for bootstrapping."""
        if not self._host:
            return None
        peer_id = self.get_peer_id()
        addrs = self._host.get_addrs()
        if addrs:
            return f"{addrs[0]}/p2p/{peer_id}"
        return None
    
    async def subscribe(
        self,
        topic: str,
        handler: Callable[[bytes], Awaitable[None]],
    ) -> None:
        """
        Subscribe to a topic with a message handler.
        
        Args:
            topic: Topic name (e.g., "hyperspace/results")
            handler: Async function to handle incoming messages
        """
        if topic not in self._subscriptions:
            self._subscriptions[topic] = []
        self._subscriptions[topic].append(handler)
        
        async def topic_handler(msg):
            for h in self._subscriptions.get(topic, []):
                try:
                    await h(msg.data)
                except Exception as e:
                    logger.error(f"Handler error: {e}")
        
        await self._pubsub.subscribe(topic, topic_handler)
        logger.info(f"Subscribed to topic: {topic}")
    
    async def publish(self, topic: str, data: bytes) -> None:
        """
        Publish a message to a topic.
        
        Args:
            topic: Topic name
            data: Message data as bytes
        """
        if not self._pubsub:
            raise RuntimeError("Node not started")
        
        await self._pubsub.publish(topic, data)
        logger.debug(f"Published to {topic}: {len(data)} bytes")
    
    async def publish_message(self, topic: str, message: NetworkMessage) -> None:
        """Publish a NetworkMessage to a topic."""
        await self.publish(topic, message.to_json().encode())
