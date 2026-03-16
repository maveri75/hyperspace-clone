"""CLI entry point for Hyperspace."""

import asyncio
import logging
import sys
import signal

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
@click.option("--bootstrap", is_flag=True, help="Run as bootstrap node")
@click.option("--agent", is_flag=True, help="Run as research agent")
@click.option("--research", is_flag=True, help="Enable research mode")
@click.option("--port", type=int, default=0, help="Port to listen on")
@click.option("--bootstrap-addr", multiple=True, help="Bootstrap peer multiaddress")
@click.option("--max-experiments", type=int, default=1000, help="Max experiments")
@click.option("--interval", type=float, default=5.0, help="Seconds between experiments")
def start(
    bootstrap: bool,
    agent: bool,
    research: bool,
    port: int,
    bootstrap_addr: tuple,
    max_experiments: int,
    interval: float,
):
    """Start a Hyperspace node."""
    if bootstrap:
        asyncio.run(run_bootstrap_node(port))
    elif agent and research:
        asyncio.run(run_research_agent(port, list(bootstrap_addr), max_experiments, interval))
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
    click.echo("Press Ctrl+C to stop.\n")
    
    # Run until cancelled
    shutdown = asyncio.Event()
    
    def handle_signal():
        click.echo("\nShutting down...")
        shutdown.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    await shutdown.wait()
    await node.stop()


async def run_research_agent(
    port: int,
    bootstrap_peers: list,
    max_experiments: int,
    interval: float,
) -> None:
    """Run a research agent."""
    capabilities = detect_hardware()
    logger.info(f"Detected hardware: GPU={capabilities.has_gpu}, Cores={capabilities.cpu_cores}")
    
    node = HyperspaceNode(port=port, bootstrap_peers=bootstrap_peers)
    await node.start()
    
    click.echo(f"\nResearch agent starting!")
    click.echo(f"Agent ID: {capabilities.agent_id}")
    click.echo(f"Hardware: {'GPU' if capabilities.has_gpu else 'CPU'}-only")
    click.echo(f"Peer ID: {node.get_peer_id()}")
    click.echo(f"Listening on: {node.get_multiaddr()}")
    
    agent = ResearchAgent(
        capabilities=capabilities,
        node=node,
        max_experiments=max_experiments,
        experiment_interval=interval,
    )
    
    await node.subscribe("hyperspace/results", agent.handle_network_result)
    
    click.echo(f"\nRunning experiments (max {max_experiments})...")
    click.echo("Press Ctrl+C to stop.\n")
    
    shutdown = asyncio.Event()
    
    def handle_signal():
        click.echo("\nStopping agent...")
        agent.stop()
        shutdown.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    try:
        async for result in agent.run_loop():
            status = "IMPROVEMENT!" if result.improvement > 0 else ""
            click.echo(
                f"  [{agent._experiment_count}/{max_experiments}] "
                f"{result.experiment_type}: {result.metric_value:.4f} "
                f"(improvement: {result.improvement:+.4f}) {status}"
            )
            
            if shutdown.is_set():
                break
    except Exception as e:
        logger.error(f"Agent error: {e}")
    
    stats = agent.get_stats()
    click.echo(f"\nAgent finished:")
    click.echo(f"  Experiments run: {stats['experiments_run']}")
    click.echo(f"  Results received: {stats['results_received']}")
    click.echo(f"  Best metric: {stats['best_metric']:.4f}")
    
    await node.stop()


if __name__ == "__main__":
    main()
