#!/usr/bin/env python3
"""
Genetic Kick Breeder - Creates offspring from parent kick configs via mutation & crossover.

Usage:
    python breed_kicks.py --parent-dir winners/ --offspring 5 --output-dir gen_1
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Any, List


def load_config(filepath: str) -> Dict:
    """Load kick config from JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_config(config: Dict, filepath: str) -> None:
    """Save kick config to JSON."""
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)


def crossover_values(val_a: float, val_b: float, blend_ratio: float = 0.5) -> float:
    """Blend two values with optional jitter."""
    jitter = random.gauss(blend_ratio, 0.05)
    jitter = max(0.2, min(0.8, jitter))
    return val_a * jitter + val_b * (1 - jitter)


def mutate_value(value: float, min_val: float, max_val: float, mutation_rate: float = 0.3, variance: float = 0.15) -> float:
    """Mutate a single value with Gaussian noise."""
    if random.random() < mutation_rate:
        factor = random.gauss(1.0, variance)
        value = value * factor
    return max(min_val, min(max_val, value))


def breed_offspring(parent_configs: List[Dict], offspring_id: int, generation: int) -> Dict:
    """Create offspring by crossover and mutation of parent configs."""
    # Start with random parent
    offspring = random.choice(parent_configs)
    offspring = json.loads(json.dumps(offspring))  # Deep copy

    # Crossover with second parent if available
    if len(parent_configs) > 1:
        parent2 = random.choice(parent_configs)

        # Crossover pitch envelope
        for i in range(1, 9):
            key = f'freq{i}'
            if key in offspring['pitch_envelope'] and key in parent2['pitch_envelope']:
                offspring['pitch_envelope'][key] = crossover_values(
                    offspring['pitch_envelope'][key],
                    parent2['pitch_envelope'][key]
                )

        # Crossover time envelope
        for i in range(1, 9):
            key = f'time{i}'
            if key in offspring['time_envelope'] and key in parent2['time_envelope']:
                offspring['time_envelope'][key] = crossover_values(
                    offspring['time_envelope'][key],
                    parent2['time_envelope'][key]
                )

        # Crossover drive envelope
        for i in range(1, 9):
            key = f'drive{i}'
            if key in offspring['drive_envelope'] and key in parent2['drive_envelope']:
                offspring['drive_envelope'][key] = crossover_values(
                    offspring['drive_envelope'][key],
                    parent2['drive_envelope'][key]
                )

        # Crossover amplitude envelope
        offspring['amplitude_envelope']['hold_ms'] = crossover_values(
            offspring['amplitude_envelope']['hold_ms'],
            parent2['amplitude_envelope']['hold_ms']
        )
        offspring['amplitude_envelope']['decay_ms'] = crossover_values(
            offspring['amplitude_envelope']['decay_ms'],
            parent2['amplitude_envelope']['decay_ms']
        )

        # Crossover synthesis parameters
        offspring['synthesis']['noise_mix'] = crossover_values(
            offspring['synthesis']['noise_mix'],
            parent2['synthesis']['noise_mix']
        )
        offspring['synthesis']['volume_db'] = crossover_values(
            offspring['synthesis']['volume_db'],
            parent2['synthesis']['volume_db']
        )

    # Mutation phase
    # Mutate pitch envelope (keep freq8 at 40Hz)
    for i in range(1, 8):
        key = f'freq{i}'
        offspring['pitch_envelope'][key] = mutate_value(
            offspring['pitch_envelope'][key],
            min_val=50, max_val=6000, mutation_rate=0.4, variance=0.2
        )
    offspring['pitch_envelope']['freq8'] = 40.0  # Lock sub frequency

    # Mutate time envelope (keep increasing)
    offspring['time_envelope']['time1'] = 0.0
    prev_time = 0.0
    for i in range(2, 9):
        key = f'time{i}'
        current = offspring['time_envelope'][key]
        current = mutate_value(current, min_val=prev_time+0.5, max_val=70.0, mutation_rate=0.3, variance=0.1)
        offspring['time_envelope'][key] = current
        prev_time = current

    # Mutate drive envelope
    for i in range(1, 9):
        key = f'drive{i}'
        offspring['drive_envelope'][key] = mutate_value(
            offspring['drive_envelope'][key],
            min_val=0.1, max_val=2.0, mutation_rate=0.4, variance=0.2
        )

    # Mutate amplitude envelope
    offspring['amplitude_envelope']['hold_ms'] = mutate_value(
        offspring['amplitude_envelope']['hold_ms'],
        min_val=100, max_val=180, mutation_rate=0.3, variance=0.15
    )
    offspring['amplitude_envelope']['decay_ms'] = mutate_value(
        offspring['amplitude_envelope']['decay_ms'],
        min_val=20, max_val=70, mutation_rate=0.3, variance=0.15
    )

    # Mutate synthesis parameters
    offspring['synthesis']['noise_mix'] = mutate_value(
        offspring['synthesis']['noise_mix'],
        min_val=0.0, max_val=0.3, mutation_rate=0.2, variance=0.15
    )
    offspring['synthesis']['volume_db'] = mutate_value(
        offspring['synthesis']['volume_db'],
        min_val=-10.0, max_val=-3.0, mutation_rate=0.2, variance=0.1
    )

    # Mutate circuit blends (randomly reshuffle proportions)
    if random.random() < 0.5:  # 50% chance to mutate blends
        for i in range(8):
            if random.random() < 0.3:  # 30% chance per blend
                circuits = ['tanh', 'hard_clip', 'sine', 'diode', 'bit_crush', 'fold', 'soft_clip', 'asymmetric']
                num_circuits = random.randint(1, 3)
                selected = random.sample(circuits, num_circuits)
                weights = [random.uniform(0.1, 1.0) for _ in selected]
                total = sum(weights)
                offspring['circuit_blends'][i] = {c: w/total for c, w in zip(selected, weights)}

    # Update metadata
    offspring['metadata']['name'] = f'offspring_{offspring_id:03d}'
    offspring['metadata']['generation'] = generation
    offspring['metadata']['parents'] = [p.get('metadata', {}).get('name', 'unknown') for p in parent_configs]

    return offspring


def main():
    parser = argparse.ArgumentParser(
        description='Breed offspring kicks from parent configs',
        epilog='Example: python breed_kicks.py --parent-dir winners/ --offspring 5 --output-dir gen_1'
    )

    parser.add_argument('--parent-dir', type=str, required=True, help='Directory containing parent kick configs')
    parser.add_argument('--offspring', type=int, required=True, help='Number of offspring to generate')
    parser.add_argument('--output-dir', type=str, default='gen_1', help='Output directory')
    parser.add_argument('--generation', type=int, default=1, help='Generation number')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')

    args = parser.parse_args()

    # Seed RNG
    if args.seed:
        random.seed(args.seed)

    # Load parent configs
    parent_dir = Path(args.parent_dir)
    if not parent_dir.exists():
        print(f"ERROR: Parent directory not found: {parent_dir}", file=sys.stderr)
        sys.exit(1)

    parent_files = list(parent_dir.glob('*.json'))
    if not parent_files:
        print(f"ERROR: No JSON configs found in {parent_dir}", file=sys.stderr)
        sys.exit(1)

    parent_configs = [load_config(str(f)) for f in parent_files]

    # Create output directory
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"ERROR: Could not create output directory: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Genetic Kick Breeder - Gen {args.generation}")
    print(f"{'='*60}")
    print(f"Parents: {len(parent_configs)} (from {parent_dir})")
    print(f"Offspring: {args.offspring}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # Breed offspring
    offspring_count = 0
    for i in range(args.offspring):
        try:
            offspring = breed_offspring(parent_configs, i + 1, args.generation)
            filename = f"offspring_g{args.generation}_{i+1:03d}.json"
            filepath = output_dir / filename
            save_config(offspring, str(filepath))
            print(f"✓ {filename}")
            offspring_count += 1
        except Exception as e:
            print(f"✗ Failed to breed offspring {i+1}: {e}")

    print(f"\n{'='*60}")
    print(f"✓ Generated {offspring_count}/{args.offspring} offspring")
    print(f"Next: Listen, move winners to winners/ folder")
    print(f"Then: python breed_kicks.py --parent-dir winners/ --offspring 5 --output-dir gen_2 --generation 2")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
