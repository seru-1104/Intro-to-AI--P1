import numpy as np
import random
from math import comb
from itertools import combinations

def initialize_array(N, k):
    arr = np.random.randint(0, 2, size=(N, k))
    return arr

def missing_combinations(arr, k, t=2, v=2):
    N = arr.shape[0]
    param_pairs = list(combinations(range(k), t))
    req_combs = {pair: set((x, y) for x in range(v) for y in range(v))
                 for pair in param_pairs}

    for row in arr:
        for pair in param_pairs:
            cmb = (row[pair[0]], row[pair[1]])
            if cmb in req_combs[pair]:
                req_combs[pair].discard(cmb)

    return sum(len(missing) for missing in req_combs.values())


def simulated_annealing(k, v=2, t=2, alpha=0.99):
    N = max(v ** t, int(1.5 * k + v))

    arr = initialize_array(N, k)
    best_arr = arr.copy()
    best_cost = missing_combinations(arr, k, t, v)
    curr_cost = best_cost

    temp = k
    frozen_factor = max(1, v ** t * comb(k, t))
    frozen_count = 0
    iters = 0

    while temp > 1e-3:
        iters += 1
        col = random.randint(0, k - 1)
        best_neighbor = None
        best_neighbor_cost = float('inf')

        for row in range(N):
            neighbor = arr.copy()
            neighbor[row, col] = 1 - neighbor[row, col]
            neighbor_cost = missing_combinations(neighbor, k, t, v)

            if neighbor_cost < best_neighbor_cost:
                best_neighbor_cost = neighbor_cost
                best_neighbor = neighbor.copy()

        delta = best_neighbor_cost - curr_cost

        if delta < 0:
            arr = best_neighbor.copy()
            curr_cost = best_neighbor_cost

            if best_neighbor_cost < best_cost:
                best_arr = best_neighbor.copy()
                best_cost = best_neighbor_cost
                frozen_count = 0
            else:
                frozen_count += 1
        elif random.random() < np.exp(-delta / temp):
            arr = best_neighbor.copy()
            curr_cost = best_neighbor_cost
            frozen_count += 1
        else:
            frozen_count += 1

        temp *= alpha

        if best_cost == 0:
            return best_arr.tolist(), iters, "Solution Found"

        if frozen_count >= frozen_factor:
            return "Solution not achieved", iters, "Frozen Criterion Met"

    return "Solution not achieved", iters, "Final Temperature Reached"

all_results = []

for k_val in [5, 6, 7]:
    print(f"\n--- Running Experiments for k={k_val} (30 times) ---")
    for i in range(30):
        sol, iters, stop_crit = simulated_annealing(k=k_val)
        success = 'Yes' if sol != "Solution not achieved" else 'No'
        result_row = {
            'k': k_val,
            'Run': i + 1,
            'Success': success,
            'Iterations': iters,
            'Stop Criterion': stop_crit
        }
        all_results.append(result_row)
        print(
            f"Run {i + 1}: Is it success or not? = \"{success}\", Reason for stop = \"{stop_crit}\", Num of iterations = {iters}")

print("\n\n--- Overall Experiment Summary ---")
header = f"{'k':<5}{'Successful Runs':<20}{'Avg Iterations':<20}"
print(header)
print("-" * len(header))

for k_val in [5, 6, 7]:
    k_results = [r for r in all_results if r['k'] == k_val]
    success_count = sum(1 for r in k_results if r['Success'] == 'Yes')
    if k_results:
        avg_iters = sum(r['Iterations'] for r in k_results) / len(k_results)
    else:
        avg_iters = 0

    print(f"{k_val:<5}{success_count:<20}{avg_iters:<20.2f}")

print("\n\n--- Detailed Statistics ---")
for k_val in [5, 6, 7]:
    k_results = [r for r in all_results if r['k'] == k_val]
    success_count = sum(1 for r in k_results if r['Success'] == 'Yes')
    frozen_count = sum(1 for r in k_results if r['Stop Criterion'] == 'Frozen Criterion Met')
    final_temp_count = sum(1 for r in k_results if r['Stop Criterion'] == 'Final Temperature Reached')
    iters_list = [r['Iterations'] for r in k_results]
    min_iter = min(iters_list)
    max_iter = max(iters_list)
    avg_iter = sum(iters_list) / len(iters_list)

    print(f"\nFor k={k_val}:")
    print(f"  Solution Found is {success_count}/30 which is {success_count / 30 * 100:.1f}%")
    print(f"  Frozen Criterion Met is {frozen_count}/30 which is {frozen_count / 30 * 100:.1f}%")
    print(f"  Final Temperature is {final_temp_count}/30 which is {final_temp_count / 30 * 100:.1f}%")
    print(f"  Minimum number of Iterations are {min_iter} and Max are {max_iter} and Avg are {avg_iter:.2f}")