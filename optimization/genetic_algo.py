import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
import random

class FeatureSelectionGA:
    def __init__(self, X, y, pop_size=20, num_generations=10, mutation_rate=0.05):
        self.X = X if isinstance(X, np.ndarray) else X.values
        self.y = y if isinstance(y, np.ndarray) else y.values
        self.pop_size = pop_size
        self.num_generations = num_generations
        self.mutation_rate = mutation_rate
        self.num_features = self.X.shape[1]
        self.clf = DecisionTreeClassifier(max_depth=5, random_state=42) # Faster evaluation
        
        self.best_chromosome = None
        self.best_fitness = -1

    def init_population(self):
        # Binary chromosomes: 1 -> feature selected, 0 -> not selected
        # Ensure at least one feature is selected per chromosome
        pop = np.random.randint(2, size=(self.pop_size, self.num_features))
        for p in pop:
            if p.sum() == 0:
                p[np.random.randint(0, self.num_features)] = 1
        return pop

    def fitness(self, chromosome):
        if chromosome.sum() == 0:
            return 0.0
        
        # Select features
        X_selected = self.X[:, chromosome == 1]
        
        # 3-fold cross validation score
        scores = cross_val_score(self.clf, X_selected, self.y, cv=3, scoring='accuracy')
        acc = scores.mean()
        
        # Add a tiny penalty for number of features to encourage sparsity
        penalty = 0.001 * chromosome.sum()
        return acc - penalty

    def crossover(self, parent1, parent2):
        # Uniform crossover
        child = np.copy(parent1)
        mask = np.random.rand(self.num_features) > 0.5
        child[mask] = parent2[mask]
        if child.sum() == 0:
            child[np.random.randint(0, self.num_features)] = 1
        return child

    def mutate(self, chromosome):
        for i in range(self.num_features):
            if random.random() < self.mutation_rate:
                chromosome[i] = 1 - chromosome[i]
        if chromosome.sum() == 0:
            chromosome[np.random.randint(0, self.num_features)] = 1
        return chromosome

    def run(self):
        population = self.init_population()
        
        for generation in range(self.num_generations):
            fitness_scores = [self.fitness(chrom) for chrom in population]
            
            # Find best in this gen
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_chromosome = population[best_idx].copy()
                
            print(f"Gen {generation+1}/{self.num_generations} - Best Fitness: {self.best_fitness:.4f}")
            
            # Selection (Tournament)
            new_population = []
            for _ in range(self.pop_size):
                i, j = np.random.randint(0, self.pop_size, 2)
                parent1 = population[i] if fitness_scores[i] > fitness_scores[j] else population[j]
                
                i, j = np.random.randint(0, self.pop_size, 2)
                parent2 = population[i] if fitness_scores[i] > fitness_scores[j] else population[j]
                
                # Crossover & Mutate
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                new_population.append(child)
                
            population = np.array(new_population)
            
        print("GA Feature Selection Complete.")
        print(f"Best selected feature mask: {self.best_chromosome}")
        return self.best_chromosome

if __name__ == "__main__":
    from preprocessing.clean_data import load_and_clean_data
    import os
    X, y, _ = load_and_clean_data("../data/diabetes.csv")
    if X is not None:
        ga = FeatureSelectionGA(X, y, pop_size=10, num_generations=5)
        best_features = ga.run()
