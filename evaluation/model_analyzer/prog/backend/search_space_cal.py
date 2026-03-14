def format_time(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"

def calculate_combinations(search_space):
    total_combinations = 1
    for param_values in search_space.values():
        total_combinations *= len(param_values)
    return total_combinations

# Example usage:
search_space = {
    "max_depth": [3, 6, 9, 12, 15, 18, 21],
    "learning_rate": [ 0.01, 0.07, 0.13, 0.18, 0.24, 0.3],
    "subsample": [0.6, 0.68, 0.76, 0.84, 0.92, 1.0],
    "colsample_bytree": [0.6, 0.68, 0.76, 0.84, 0.92, 1.0],
    "gamma": [ 1, 3, 5,7,8]
}

combinations = calculate_combinations(search_space)
print(f"Total combinations: {combinations}")

import itertools


def adjust_search_space(search_space, target_combinations):
    current_combinations = calculate_combinations(search_space)
    
    if current_combinations == target_combinations:
        return search_space
    
    ratio = (target_combinations / current_combinations) ** (1 / len(search_space))
    
    new_search_space = {}
    for param, values in search_space.items():
        new_length = max(2, round(len(values) * ratio))
        if isinstance(values[0], int):
            new_values = list(range(min(values), max(values) + 1, max(1, (max(values) - min(values)) // (new_length - 1))))
        elif isinstance(values[0], float):
            new_values = [round(min(values) + i * (max(values) - min(values)) / (new_length - 1), 2) for i in range(new_length)]
        else:
            new_values = values  # Keep categorical values as is
        new_search_space[param] = new_values[:new_length]
    
    return new_search_space

# Example usage:
target_combinations = 20000
adjusted_space = adjust_search_space(search_space, target_combinations)

print("Adjusted search space:")
for param, values in adjusted_space.items():
    print(f'"{param}": {values},')

avg_time_per_trial = 2.84  # seconds
total_trials = calculate_combinations(adjusted_space)
aprox_time_seconds = total_trials * avg_time_per_trial

print(f"Estimated total trials: {total_trials}")
print(f"Estimated time: {format_time(aprox_time_seconds)}")

