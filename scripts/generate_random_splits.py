#
original_list =  [ [1], [2], [0,4]]
import random

def generate_random_combination(original_list, n_combination=5):
    combinations = []
    values = [item for sublist in original_list for item in sublist]
    for i in range(num_splits):
        random.shuffle(values)
        split = []
        index = 0
        for sublist in original_list:
            split.append(values[index:index + len(sublist)])
            index += len(sublist)
        combinations.append(split)
    return combinations

seed = 42
random.seed(seed)
num_splits = 5
random_combinations = generate_random_combination(original_list, num_splits)
for i, c in enumerate(random_combinations):
    print(f"Combination {i+1}: {c}")
# Combination 1: [[3, 1], [2], [4, 0]]
# Combination 2: [[4, 2], [3], [0, 1]]
# Combination 3: [[0, 2], [3], [4, 1]]
# Combination 4: [[2, 3], [4], [1, 0]]
# Combination 5: [[0, 1], [4], [2, 3]]
# new compositions fixing 0 in training
# Combination 1: [[0, 3], [2], [4, 1]]
# Combination 2: [[0, 1], [4], [3, 2]]
# Combination 3: [[0, 4], [2], [3, 1]]
# Combination 4: [[0, 2], [3], [4, 1]]
# Combination 5: [[0, 3], [4], [1, 2]]
#
# Process finished with exit code 0
# 2.03.2026
# the HPO now uses partition 3 so the new configurations are:
# Combination 1: [[0], [2], [4, 1]]
# Combination 2: [[1], [4], [0, 2]]
# Combination 3: [[4], [2], [0, 1]]
# Combination 4: [[2], [0], [4, 1]]
# Combination 5: [[0], [4], [1, 2]]
#
# Process finished with exit code 0