"""CLI entry point for Hyperspace."""

import asyncio
import logging
import signal
import sys
from typing import Optional

import click

from hyperspace import __version__
from hyperspace.node import HyperspaceNode
from hyperspace.agent import ResearchAgent
from hyperspace.hardware import detect_hardware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version=__version__)
def main():
    """Hyperspace Clone - Distributed ML Research Network."""
    pass


@main.command()
@click.option(
    "--bootstrap",
    is_flag=True,
    help="Run as bootstrap node for network discovery",
)
@click.option(
    "--agent",
    is_flag=True,
    help="Run as research agent",
)
@click.option(
    "--research",
    is_flag=True,
    help="Enable research mode (run experiments)",
)
@click.option(
    "--port",
    type=int,
    default=0,
    help="Port to listen on (0 = random)",
)
@click.option(
    "--bootstrap-addr",
    multiple=True,
    help="Bootstrap peer multiaddress (can specify multiple)",
)
@click.option(
    "--max-experiments",
    type=int,
    default=1000,
    help="Maximum experiments to run",
)
@click.option(
    "--interval",
    type=float,
    default=5.0,
    help="Seconds between experiments",
)
def start(
    bootstrap: bool,
    agent: bool,
    research: bool,
    port: int,
    bootstrap_addr: tuple,
    max_experiments: int,
    interval: float,
):
    """
    Start a Hyperspace node.
    
    Examples:
    
        # Start a bootstrap node
        hyperspace start --bootstrap --port 4001
        
        # Start a research agent
        hyperspace start --agent --research --bootstrap-addr /ip4/127.0.0.1/tcp/4001/p2p/QmXXX...
    """
    if bootstrap:
        asyncio.run(run_bootstrap_node(port))
    elif agent and research:
        asyncio.run(run_research_agent(
            port=port,
            bootstrap_peers=list(bootstrap_addr),
            max_experiments=max_experiments,
            interval=interval,
        ))
    else:
        click.echo("Error: Must specify --bootstrap OR (--agent AND --research)")
        sys.exit(1)


async def run_bootstrap_node(port: int) -> None:
    """Run a bootstrap node."""
    logger.info(f"Starting bootstrap node on port {port}")
    
    node = HyperspaceNode(port=port)
    await node.start()
    
    addr = node.get_multiaddr()
    click.echo(f"\nBootstrap node running!")
    click.echo(f"Multiaddr: {addr}")
    click.echo("\nUse this address with --bootstrap-addr to connect agents.\n")
    
    # Run until interrupted
    shutdown_event = asyncio.Event()
    
    def handle_signal():
        logger.info("Shutdown requested")
        shutdown_event.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    await shutdown_event.wait()
    await node.stop()


async def run_research_agent(
    port: int,
    bootstrap_peers: list,
    max_experiments: int,
    interval: float,
) -> None:
    """Run a research agent."""
    # Detect hardware
    capabilities = detect_hardware()
    logger.info(f"Detected hardware: GPU={capabilities.has_gpu}, Cores={capabilities.cpu_cores}")
    
    # Create P2P node
    node = HyperspaceNode(
        port=port,
        bootstrap_peers=bootstrap_peers,
    )
    await node.start()
    
    click.echo(f"\nResearch agent starting!")
    click.echo(f"Agent ID: {capabilities.agent_id}")
    click.echo(f"Hardware: {'GPU' if capabilities.has_gpu else 'CPU'}-only")
    click.echo(f"Peer ID: {node.get_peer_id()}")
    
    # Create agent
    agent = ResearchAgent(
        capabilities=capabilities,
        node=node,
        max_experiments=max_experiments,
        experiment_interval=interval,
    )
    
    # Subscribe to results from other agents
    await node.subscribe(
        "hyperspace/results",
        agent.handle_network_result,
    )
    
    # Handle shutdown
    shutdown_event = asyncio.Event()
    
    def handle_signal():
        click.echo("\nStopping agent...")
        agent.stop()
        shutdown_event.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    # Run agent loop
    click.echo(f"\nRunning experiments (max {max_experiments})...\n")
    
    try:
        async for result in agent.run_loop():
            status = "IMPROVEMENT!" if result.improvement > 0 else ""
            click.echo(
                f"  [{agent._experiment_count}/{max_experiments}] "
                f"{result.experiment_type}: {result.metric_value:.4f} "
                f"(improvement: {result.improvement:+.4f}) {status}"
            )
            
            if shutdown_event.is_set():
                break
    except Exception as e:
        logger.error(f"Agent error: {e}")
    
    # Print stats
    stats = agent.get_stats()
    click.echo(f"\nAgent finished:")
    click.echo(f"  Experiments run: {stats['experiments_run']}")
    click.echo(f"  Results received: {stats['results_received']}")
    click.echo(f"  Best metric: {stats['best_metric']:.4f}")
    
    await node.stop()


if __name__ == "__main__":
    main()
