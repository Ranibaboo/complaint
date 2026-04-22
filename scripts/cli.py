"""
scripts/cli.py - Command-line interface for the complaint routing system.

Usage examples:
  python scripts/cli.py route --text "Water supply cut off for 3 days"
  python scripts/cli.py route --audio complaint.wav
  python scripts/cli.py train
  python scripts/cli.py evaluate
"""

import sys
import json
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()
logging.basicConfig(level=logging.WARNING)


def cmd_train(args):
    """Train all models."""
    import yaml
    from scripts.train import train_all_models

    console.print("[bold cyan]Starting model training...[/bold cyan]")
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    metrics = train_all_models(config)
    console.print("[bold green]Training complete![/bold green]")


def cmd_route(args):
    """Route a single complaint."""
    from src.pipeline.inference import ComplaintRoutingPipeline

    pipe = ComplaintRoutingPipeline()
    with console.status("Loading models..."):
        pipe.load()

    if args.text:
        result = pipe.process(text=args.text)
    elif args.audio:
        result = pipe.process(audio_path=args.audio)
    elif args.video:
        result = pipe.process(video_path=args.video)
    else:
        console.print("[red]Provide --text, --audio, or --video[/red]")
        return

    _display_result(result, args)


def _display_result(result: dict, args=None):
    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        return

    priority_colors = {"High": "red", "Medium": "yellow", "Low": "green"}
    priority = result.get("priority", "?")
    color = priority_colors.get(priority, "white")

    summary = (
        f"[bold]Complaint ID:[/bold]  {result['complaint_id']}\n"
        f"[bold]Language:[/bold]      {result.get('language', '?')}\n"
        f"[bold]Priority:[/bold]      [{color}]{priority}[/{color}] "
        f"(confidence: {result.get('priority_confidence', 0):.1%})\n"
        f"[bold]ETA:[/bold]           {result.get('eta_days', '?')} days\n"
        f"[bold]Latency:[/bold]       {result.get('processing_time_ms', '?')} ms\n"
    )
    console.print(Panel(summary, title="[bold]Routing Result[/bold]", border_style="cyan"))

    officer = result.get("assigned_officer")
    if officer:
        console.print(f"Assigned Officer: {officer['name']} ({officer['department']})")
        console.print(f"Skills: {', '.join(officer['skills'])}")
        console.print(f"Workload: {officer['active_complaints']} active cases")
        console.print(f"Score: {officer['workload_adjusted_score']:.4f}")
        console.print(f"Explanation: {officer['explanation']}")

    # Similar complaints
    similar = result.get("similar_complaints", [])
    if similar:
        print("Similar Complaints:")
        for sc in similar[:3]:
            sid = str(sc['complaint_id'])
            scr = str(round(sc['similarity_score'] * 100, 1))
            print(f"  {sid} | Similarity: {scr}%")

    if hasattr(args, "json") and args.json:
        print(json.dumps(result, indent=2))


def cmd_evaluate(args):
    """Run full evaluation suite."""
    import yaml
    from src.pipeline.inference import ComplaintRoutingPipeline
    from src.data_generator import generate_complaints, records_to_dataframe
    from src.evaluation.evaluator import SystemEvaluator, print_evaluation_report

    console.print("[bold cyan]Loading pipeline...[/bold cyan]")
    pipe = ComplaintRoutingPipeline()
    pipe.load()

    console.print("[bold cyan]Generating test data...[/bold cyan]")
    test_complaints = generate_complaints(n=60)
    df = records_to_dataframe(test_complaints)
    texts = df["text"].tolist()
    true_priorities = df["true_priority"].fillna("Medium").tolist()
    true_etas = df["true_eta_days"].fillna(7.0).tolist()

    evaluator = SystemEvaluator(pipe)

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    save_path = "data/models/eval_report.json"
    report = evaluator.run_full_evaluation(
        texts, true_priorities, true_etas,
        save_path=save_path,
    )
    print_evaluation_report(report)
    console.print(f"\n[bold green]Report saved → {save_path}[/bold green]")


def main():
    parser = argparse.ArgumentParser(
        description="Complaint Auto-Routing System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/cli.py train
  python scripts/cli.py route --text "Water supply cut off for 3 days"
  python scripts/cli.py route --audio recording.wav
  python scripts/cli.py evaluate
        """,
    )
    subparsers = parser.add_subparsers(dest="command")

    # train
    subparsers.add_parser("train", help="Train all models")

    # route
    route_p = subparsers.add_parser("route", help="Route a complaint")
    route_p.add_argument("--text",  type=str, help="Complaint text")
    route_p.add_argument("--audio", type=str, help="Path to audio file")
    route_p.add_argument("--video", type=str, help="Path to video file")
    route_p.add_argument("--json",  action="store_true", help="Also print full JSON")

    # evaluate
    subparsers.add_parser("evaluate", help="Run full evaluation suite")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "route":
        cmd_route(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()