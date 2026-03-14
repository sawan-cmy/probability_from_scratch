# Probability for Machine Learning & Computer Science

A comprehensive guide to fundamental probability theory and its applications in Artificial Intelligence, Machine Learning, and Computer Science, with practical Python implementations and visualizations.

## 📚 Overview

This project teaches probability theory from first principles specifically for AI/ML and CS using Jupyter notebooks. Each concept includes mathematical explanations, code implementations, and interactive visualizations to build intuition on how algorithms and machine learning models work under the hood.

**Perfect for:**
- Students learning ML and AI
- Data scientists refreshing mathematical foundations
- Anyone interested in the probability behind Neural Networks, Classification, and Bayesian inference

## 🎲 A Quick Primer: Beginner Probability Concept

At its core, probability theory is the mathematical framework for quantifying uncertainty. In computer science and machine learning, this allows us to make informed decisions when data is noisy or incomplete.

### Code Example: Simulating a Fair Coin
Let's write a simple Python script to demonstrate the **Law of Large Numbers**, which states that as the number of trials increases, the empirical probability (observed frequency) approaches the theoretical probability.

```python
import random

def simulate_coin_tosses(num_tosses):
    """Simulates a series of fair coin tosses and calculates the probability of getting Heads."""
    heads_count = 0
    for _ in range(num_tosses):
         # random.choice picks an element randomly from the list
         toss_result = random.choice(['Heads', 'Tails'])
         if toss_result == 'Heads':
             heads_count += 1
             
    # Calculate the empirical probability
    probability_of_heads = heads_count / num_tosses
    return probability_of_heads

# Run simulations with increasing number of tosses
for tosses in [10, 100, 1000, 10000, 100000]:
    prob = simulate_coin_tosses(tosses)
    print(f"Tosses: {tosses:<7} | Probability of Heads: {prob:.4f}")
```

**Output:**
```text
Tosses: 10      | Probability of Heads: 0.6000
Tosses: 100     | Probability of Heads: 0.4800
Tosses: 1000    | Probability of Heads: 0.5080
Tosses: 10000   | Probability of Heads: 0.4926
Tosses: 100000  | Probability of Heads: 0.5008
```
As you can see, the more tosses we perform, the closer our experimental probability gets to the exact theoretical probability of **`0.5`**.

### ➕ Basic Rules of Probability

#### 1. Addition Rule (Mutually Exclusive Events)
The probability of either event A **OR** event B occurring when they cannot happen at the same time: 

$$P(A \cup B) = P(A) + P(B)$$

#### 2. Multiplication Rule (Independent Events)
The probability of both event A **AND** event B occurring when they don't affect each other:

$$P(A \cap B) = P(A) \times P(B)$$

### 🎲 Conditional Probability and Independence

**Conditional Probability** is the probability of an event occurring *given* that another event has already occurred. This is written as `P(A|B)`.

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

#### Code Example: Drawing Cards Without Replacement
Let's simulate pulling cards from a standard deck to observe conditional probability.

```python
import random

def simulate_card_draws(num_experiments):
    """Simulates drawing two cards sequentially to find P(Second is Ace | First was Ace)."""
    # Standard deck has 52 cards, 4 of which are Aces
    first_ace_count = 0
    both_ace_count = 0
    
    for _ in range(num_experiments):
        # Create a fresh deck for each experiment: 4 Aces (True), 48 Non-Aces (False)
        deck = [True] * 4 + [False] * 48
        random.shuffle(deck)
        
        # Draw the first card
        first_card = deck.pop() 
        if first_card:
            first_ace_count += 1
            
            # Draw the second card
            second_card = deck.pop()
            if second_card:
                both_ace_count += 1
                
    if first_ace_count == 0:
        return 0
        
    # P(Second is Ace | First was Ace) = P(Both Aces) / P(First was Ace)
    conditional_probability = both_ace_count / first_ace_count
    
    # Theoretical probability: 3 remaining Aces / 51 remaining Cards
    theoretical_prob = 3 / 51
    
    print(f"Experiments: {num_experiments}")
    print(f"Times First Card was Ace: {first_ace_count}")
    print(f"Times Both Cards were Aces: {both_ace_count}")
    print(f"\nEmpirical P(Second Ace | First Ace): {conditional_probability:.4f}")
    print(f"Theoretical P(Second Ace | First Ace): {theoretical_prob:.4f}")

# Run simulation
simulate_card_draws(100000)
```

### 📊 Visualizing the Normal (Gaussian) Distribution

The **Normal Distribution** is arguably the most important probability distribution in machine learning. Due to the Central Limit Theorem, many natural phenomena and errors form a 'bell curve'.

The equation for the Probability Density Function (PDF) is characterized by its mean ($\mu$) and standard deviation ($\sigma$).

#### Code Example: Generating a Bell Curve
```python
import numpy as np
import matplotlib.pyplot as plt

def plot_normal_distribution(mu=0, sigma=1):
    """Plots the PDF of a normal distribution."""
    # Generate 1000 evenly spaced points from -4 to 4
    x = np.linspace(-4 * sigma + mu, 4 * sigma + mu, 1000)
    
    # Calculate the PDF values for each x
    y = (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * ((x - mu) / sigma)**2)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, color='blue', linewidth=2)
    plt.fill_between(x, y, alpha=0.2, color='blue')
    
    # Add labels and title
    plt.title(f'Normal Distribution (Mean $\mu$={mu}, Std Dev $\sigma$={sigma})', fontsize=14)
    plt.xlabel('Value', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Highlight ±1 standard deviation (~68% of data)
    plt.axvline(mu - sigma, color='r', linestyle='--', label='$-1 \sigma$')
    plt.axvline(mu + sigma, color='r', linestyle='--', label='$+1 \sigma$')
    plt.legend()
    
    plt.show()

# Plot a standard normal distribution
plot_normal_distribution(mu=0, sigma=1)
```

## 🎯 Topics Covered

### 0. **Basics of Probability (Start Here)**
   - Understanding sample spaces, events, and probability axioms
   - Basic rules: Addition, Multiplication, and complements
   - Modeling a simple coin toss from scratch

### 1. **Conditional Probability**
   - The "Both Girls" problem using Monte Carlo simulation
   - The mathematical foundation for Classification models

### 2. **Normal Distribution**
   - PDF and bell curve visualization
   - Why the Normal (Gaussian) distribution is assumed in ML algorithms

### 3. **Central Limit Theorem**
   - Binomial distribution approximation with normal distribution
   - Understanding why Stochastic Gradient Descent (SGD) and mini-batch training work

### 4. **Bayes's Theorem**
   - Prior, likelihood, posterior, and evidence
   - Medical diagnosis and understanding base rates

### 5. **Naive Bayes Classifier (ML Application)**
   - Complete implementation of a text (spam) classifier from scratch
   - Applying Bayes' theorem to real-world ML problems

### 6. **Maximum Likelihood Estimation (MLE)**
   - The core mathematical framework for training ML models
   - Minimizing Negative Log-Likelihood

### 7. **Softmax and Cross-Entropy Loss**
   - Converting neural network logits to probability distributions
   - Measuring model error with Cross-Entropy Loss
   - Impact of "Temperature" scaling in LLMs

### 8. **Monte Carlo Methods**
   - Estimating probabilities through random sampling
   - Approximating PI

### 9. **Expected Value, Variance & Bias-Variance Tradeoff**
   - Expected values and measures of spread
   - The Bias-Variance tradeoff in model training

### 10. **Information Theory & Entropy**
   - Shannon Entropy and data compression
   - Huffman coding and information content

### 11. **Randomized Algorithms & Data Structures**
   - Hash tables and collision probabilities
   - Bloom Filters and false positive rates
   - Randomized Quicksort expected time complexity

### 12. **Markov Chains & Network Algorithms**
   - State transition matrices and steady-state probabilities
   - PageRank algorithm intuition
   - Queueing theory in systems and networks

## 📋 Requirements

- Python 3.7+
- `matplotlib` (for visualizations)
- `numpy` (for numerical operations)

## 🚀 Getting Started

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/probability_from_scratch.git
cd probability_from_scratch
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install jupyter matplotlib numpy
```

### Running the Notebook

Launch Jupyter Notebook:
```bash
jupyter notebook probability_from_scratch.ipynb
```

Then open the notebook in your browser and run the cells sequentially.

## 📖 How to Use This Project

1. **Read the Mathematics & AI Context**: Each section explains the theory and why it matters in ML
2. **Understand the Code**: Implementation code follows the explanation
3. **Visualize Results**: Run code cells to see plots and outputs
4. **Experiment**: Modify parameters and see how the ML concepts change

## 📁 Project Structure

```
probability_from_scratch/
├── probability_from_scratch.ipynb    # Main Jupyter notebook
├── README.md                          # This file
└── .gitignore                         # Git ignore patterns
```

## 💡 Core Insights for ML & CS

1. **All models are probabilistic** - Almost all ML predicts distributions, not just single values
2. **Loss = Negative Log Likelihood** - Training a model is just finding the MLE parameters
3. **Softmax converts to confidence** - Neural networks use Softmax to output probability distributions
4. **SGD relies on the CLT** - Random sampling in batches is stabilized by the Central Limit Theorem
5. **Bias-Variance tradeoff** - Underfitting vs Overfitting is rooted in the concepts of Expected Value and Variance
6. **Algorithms embrace randomness** - Injecting randomness makes data structures and algorithms simpler and faster (e.g., Hash Tables, Randomized Quicksort)
7. **Information is measurable** - Entropy provides a fundamental theoretical limit on data compression and communication

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

---

**Made with ❤️ for ML and AI enthusiasts**

Happy learning! 🚀
