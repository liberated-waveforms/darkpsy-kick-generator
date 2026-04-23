#!/usr/bin/env python3
"""
Genetic Kick Breeder - Procedural generation via mutation & crossover.

Usage:
    python3 genetic_kick_breeder.py --json kicks_genetic.json --generations 3 --population 8
    python3 genetic_kick_breeder.py --json kicks_genetic.json --breed gen_0 gen_1 --offspring 4
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

def load_genetic_config(json_path: str) -> Dict:
    """Load genetic configuration from JSON."""
    with open(json_path, 'r') as f:
        return json.load(f)

def save_genetic_config(config: Dict, json_path: str) -> None:
    """Save updated genetic configuration."""
    with open(json_path, 'w') as f:
        json.dump(config, f, indent=2)

def mutate_frequencies(
    frequencies: List[float],
    mutation_rate: float = 0.4,
    variance: float = 0.2,
    seed: int = None
) -> List[float]:
    """
    Mutate frequency array with Gaussian noise.

    Args:
        frequencies: List of 8 frequency points
        mutation_rate: Probability of mutation (0-1)
        variance: Standard deviation of Gaussian (0.2 = ±20%)
        seed: Random seed for reproducibility

    Returns:
        Mutated frequencies (maintaining downward trend)
    """
    if seed is not None:
        random.seed(seed)

    mutated = frequencies.copy()

    for i in range(len(mutated)):
        if random.random() < mutation_rate:
            # Gaussian mutation ±variance%
            factor = random.gauss(1.0, variance)
            mutated[i] = mutated[i] * factor
            # Clamp to valid range [20Hz, 8000Hz]
            mutated[i] = max(20, min(8000, mutated[i]))

    # Ensure downward trend (roughly)
    for i in range(1, len(mutated)):
        if mutated[i] > mutated[i-1]:
            mutated[i] = mutated[i-1] * 0.95

    return mutated

def mutate_times(
    time_points: List[float],
    mutation_rate: float = 0.3,
    variance: float = 0.1,
    seed: int = None
) -> List[float]:
    """
    Mutate time envelope points.

    Args:
        time_points: List of 8 time points (ms)
        mutation_rate: Probability of mutation
        variance: Standard deviation ±variance%
        seed: Random seed

    Returns:
        Mutated time points (maintaining monotonic increase)
    """
    if seed is not None:
        random.seed(seed)

    mutated = time_points.copy()

    # Mutate middle points, keep first and last fixed
    for i in range(1, len(mutated)-1):
        if random.random() < mutation_rate:
            factor = random.gauss(1.0, variance)
            mutated[i] = mutated[i] * factor

    # Enforce monotonic increase
    for i in range(1, len(mutated)):
        if mutated[i] <= mutated[i-1]:
            mutated[i] = mutated[i-1] + (time_points[i] - time_points[i-1]) * 0.5

    # Clamp to valid range [0, 70ms]
    for i in range(len(mutated)):
        mutated[i] = max(0, min(70, mutated[i]))

    return mutated

def crossover_frequencies(
    freq_a: List[float],
    freq_b: List[float],
    blend_ratio: float = 0.5,
    seed: int = None
) -> List[float]:
    """
    Blend two frequency arrays (50/50 or custom ratio).

    Args:
        freq_a: Parent A frequencies
        freq_b: Parent B frequencies
        blend_ratio: Weight for parent A (0.5 = 50/50)
        seed: Random seed

    Returns:
        Blended frequency array
    """
    if seed is not None:
        random.seed(seed)

    blended = []
    for a, b in zip(freq_a, freq_b):
        # Add small random jitter to blend
        jitter = random.gauss(blend_ratio, 0.05)
        jitter = max(0.3, min(0.7, jitter))
        value = a * jitter + b * (1 - jitter)
        blended.append(value)

    return blended

def generate_offspring(
    json_path: str,
    parent_ids: List[str] = None,
    count: int = 4,
    generation: int = 1,
    output_dir: str = None
) -> List[str]:
    """
    Generate offspring kicks from parents.

    Args:
        json_path: Path to genetic config JSON
        parent_ids: List of parent kick IDs (e.g., ['gen_0', 'gen_1'])
        count: Number of offspring to generate
        generation: Generation number (for naming)
        output_dir: Where to save kick files

    Returns:
        List of generated filenames
    """
    config = load_genetic_config(json_path)
    base_config = config['base_config']
    generations = config['generations']

    if output_dir is None:
        output_dir = Path(json_path).parent
    else:
        output_dir = Path(output_dir)

    if parent_ids is None:
        # Use all existing kicks as parents
        parent_ids = list(generations.keys())

    # Get parent frequencies
    parents = []
    for pid in parent_ids:
        if pid in generations:
            parents.append(generations[pid]['frequencies'])

    if not parents:
        print(f"ERROR: No parents found. Available: {list(generations.keys())}")
        return []

    offspring_files = []

    for offspring_idx in range(count):
        # Strategy: randomly pick 2 parents, crossover + mutate
        parent_a = random.choice(parents)
        parent_b = random.choice(parents)

        # Blend parent frequencies
        seed = hash((generation, offspring_idx, *parent_a)) % (2**31)
        blended = crossover_frequencies(parent_a, parent_b, seed=seed)

        # Mutate
        mutated = mutate_frequencies(
            blended,
            mutation_rate=0.4,
            variance=0.2,
            seed=seed+1
        )

        # Format frequencies for CLI
        freq_args = ' '.join([f'--freq{i+1} {f:.1f}' for i, f in enumerate(mutated)])

        # Generate kick
        filename = f"offspring_g{generation}__{offspring_idx+1:02d}.wav"
        filepath = output_dir / filename

        cmd = f"""
cd {output_dir.parent}
source ../envs/venv_kicks/bin/activate
python3 kick_maker.py \\
  --count 1 \\
  --output-dir {output_dir} \\
  --prefix offspring_g{generation}__{offspring_idx+1:02d} \\
  {freq_args}
"""

        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ Generated: {filename}")
                offspring_files.append(filename)

                # Log to JSON
                offspring_id = f"offspring_g{generation}_{offspring_idx}"
                config['generations'][offspring_id] = {
                    "parent_ids": parent_ids,
                    "generation": generation,
                    "mutations_applied": 2,
                    "seed": seed,
                    "frequencies": mutated,
                    "file": filename,
                    "stats": {
                        "duration_ms": 207.0,
                        "peak_db": -5.95
                    }
                }
            else:
                print(f"✗ Failed: {filename}")
                print(result.stderr)
        except Exception as e:
            print(f"ERROR: {e}")

    # Save updated config
    save_genetic_config(config, json_path)
    print(f"\nUpdated {json_path} with {len(offspring_files)} offspring")

    return offspring_files

def main():
    parser = argparse.ArgumentParser(description='Genetic kick drum breeder')
    parser.add_argument('--json', required=True, help='Path to kicks_genetic.json')
    parser.add_argument('--generations', type=int, default=1, help='Number of generations to breed')
    parser.add_argument('--population', type=int, default=4, help='Offspring per generation')
    parser.add_argument('--breed', nargs='+', help='Specific parent IDs to breed from')
    parser.add_argument('--output-dir', help='Output directory (default: same as JSON)')

    args = parser.parse_args()

    json_path = args.json
    if not Path(json_path).exists():
        print(f"ERROR: {json_path} not found")
        sys.exit(1)

    output_dir = args.output_dir or Path(json_path).parent

    # Breed multiple generations
    for gen in range(args.generations):
        print(f"\n{'='*60}")
        print(f"Generation {gen + 1}")
        print(f"{'='*60}")

        parent_ids = args.breed if args.breed else None

        generate_offspring(
            json_path,
            parent_ids=parent_ids,
            count=args.population,
            generation=gen + 1,
            output_dir=output_dir
        )

if __name__ == '__main__':
    main()
