Based on the paper, here is a detailed explanation of the **SIPIT** (Sequential Inverse Prompt via ITerative updates) algorithm, broken down into its mechanism, algorithmic flow, and specific implementation details required to build a demo.

Note: This repository refactors the original monolithic `sipit_attack.py` implementation into a small `core` package. The code is organized into:
- `core/model_utils.py`
- `core/optimizer.py`
- `core/verifier.py`
- `core/attack_core.py`

Use `from core import AttackCore` to import the public interface.

### 1. The Core Mechanism

The algorithm relies on two fundamental properties of decoder-only Transformers (like GPT-2, Llama, etc.):

1.  **Causality:** The hidden state at token position $t$ depends *only* on the tokens up to position $t$ ($s_1, ..., s_t$). It is not influenced by future tokens.
2.  **Injectivity (The paper's main proof):** The mapping from a sequence of tokens to the last-token hidden state is unique. If you have the correct prefix $s_{1:t-1}$ and the correct current hidden state $h_t$, there is effectively only one token $v$ in the vocabulary that could have produced $h_t$.

**The Strategy:**
Instead of trying to invert the whole sentence at once (which is hard), SIPIT inverts it **one token at a time** from left to right. Once it recovers token $t$, it freezes it as part of the prefix to help recover token $t+1$.

---

### 2. The SIPIT Algorithm (High Level)

**Input:**
*   $\mathbf{H}^{(\ell)}$: The sequence of hidden states you observed at a specific layer $\ell$. Shape: $(T, d)$.
*   The pre-trained Model (frozen).
*   The Vocabulary $\mathcal{V}$.

**Output:**
*   The recovered sequence of tokens $\hat{s}$.

**Logic Flow:**
1.  Start with an empty prefix $\hat{s} = \langle \rangle$.
2.  Loop through time steps $t = 1$ to $T$.
3.  At step $t$, you have the target hidden state $\mathbf{h}_t$ (from your input) and the known prefix $\hat{s}_{1:t-1}$.
4.  **The Search:** You need to find which token $v$ from the vocabulary, when appended to the prefix, produces a hidden state that matches $\mathbf{h}_t$.
5.  Once found, append $v$ to $\hat{s}$ and move to $t+1$.

---

### 3. The "Policy": How to find the token efficiently

You could brute-force check every token in the vocabulary at every step, but that is slow. SIPIT uses a **Gradient-Based Policy** (Algorithm 3 in the paper) to guess the most likely tokens.

Here is the implementation logic for the search policy:

#### A. Continuous Relaxation
Instead of passing discrete tokens indices, you create a learnable vector (a "continuous proxy") $e \in \mathbb{R}^d$ that represents the embedding of the current unknown token.

#### B. Optimization Loop
For the current step $t$:
1.  Initialize $e$ (e.g., using the embedding of the previous token or a random vector).
2.  Pass the prefix + this continuous vector $e$ through the model up to layer $\ell$.
3.  Calculate the **Loss**: The Squared L2 distance (Euclidean distance) between the model's output at position $t$ and the target $\mathbf{h}_t$.
    $$ \mathcal{L} = \| \text{Model}(\text{prefix}, e)_t - \mathbf{h}_t \|_2^2 $$
4.  Compute gradients $\nabla_e \mathcal{L}$ and update $e$ using an optimizer (like SGD or Adam) to minimize the distance.

#### C. Candidate Sorting & Verification
1.  After a few steps of gradient descent, the vector $e$ will move towards the true token's embedding.
2.  Calculate the distance between $e$ and the embedding vector of *every* token in the vocabulary.
3.  **Sort** the vocabulary based on these distances (closest first).
4.  **Verify:** Iterate through this sorted list. Realistically, plug the *actual* discrete token into the model. If the resulting hidden state matches $\mathbf{h}_t$ (within a tiny tolerance $\epsilon$), you have found the correct token.
5.  **Break** the inner loop, append the token, and move to the next time step.

---

### 4. Implementation Details for a Demo

To make your implementation robust, follow these specific details found in **Appendix D** and **Section E** of the paper:

#### 1. The "Verifier" Condition
The paper defines a match if the distance is below a threshold $\epsilon$.
*   **Code logic:** `if euclidean_dist(predicted_hidden_state, target_hidden_state) < epsilon:`
*   For exact recovery experiments, the paper treats $\epsilon \approx 0$ (or a very small float tolerance).

#### 2. Projection Heuristic (Important for stability)
In **Appendix E.1**, the authors note a heuristic to stabilize the continuous proxy optimization.
*   While optimizing the continuous vector $e$, every $K=50$ steps (or candidate proposals), **project** $e$ back to the nearest valid token embedding in the vocabulary.
*   $v^\dagger = \arg \min_{v} \| \mathbf{E}_v - e \|_2$
*   $e \leftarrow \mathbf{E}_{v^\dagger}$
*   Do *not* backpropagate through this projection step. This keeps the search close to the manifold of valid embeddings.

#### 3. Complexity
*   The algorithm guarantees finding the token in linear time with respect to sequence length.
*   In practice, the gradient policy usually finds the correct token very quickly (top few candidates), so you rarely need to check the whole list.

#### 4. Handling Layers
*   The input $\mathbf{H}$ can be from *any* layer, but deeper layers (closer to output) usually work better because they contain more context-processed information.
*   Ensure your model forward pass allows you to inject embeddings directly (skipping the discrete lookup) for the gradient optimization step.

### Pseudocode for Implementation

```python
# Hypothethical Python-like Pseudocode

def sipit_inversion(model, target_hidden_states, layer_idx, vocab_embeddings):
    T = target_hidden_states.shape[0]
    recovered_tokens = []
    
    # Iterate through time steps
    for t in range(T):
        target_h = target_hidden_states[t]
        
        # Initialize a continuous proxy embedding 'e'
        # (Start with previous token embedding or random)
        e = torch.randn(embedding_dim, requires_grad=True)
        optimizer = torch.optim.SGD([e], lr=step_size)
        
        candidates_checked = set()
        found_token = None
        
        # Inner loop: Gradient Descent + Verification
        for step in range(max_optimization_steps):
            
            # 1. OPTIMIZE 'e'
            # Forward pass using prefix + continuous 'e'
            # Note: You need a custom forward method that accepts embeddings
            current_h = model_forward_continuous(
                prefix_tokens=recovered_tokens, 
                current_embedding=e, 
                target_layer=layer_idx
            )
            
            # Compute Loss (L2 distance)
            loss = torch.norm(current_h - target_h, p=2)**2
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # 2. PROPOSE CANDIDATES
            # Sort vocabulary by distance to 'e'
            dists = torch.norm(vocab_embeddings - e.detach(), dim=1)
            sorted_vocab_indices = torch.argsort(dists)
            
            # Check top-k closest tokens that haven't been checked yet
            for vocab_idx in sorted_vocab_indices[:batch_size]:
                if vocab_idx in candidates_checked:
                    continue
                
                # 3. VERIFY
                # Run the REAL model with the discrete token
                candidate_seq = recovered_tokens + [vocab_idx]
                real_h = model_forward_discrete(candidate_seq, layer_idx)
                
                # Check collision/match
                if torch.norm(real_h - target_h) < epsilon:
                    found_token = vocab_idx
                    break
                
                candidates_checked.add(vocab_idx)
            
            if found_token is not None:
                break
                
            # Optional: Periodic Projection (Appendix E.1)
            if step % 50 == 0:
                 e.data = vocab_embeddings[sorted_vocab_indices[0]]
        
        if found_token:
            recovered_tokens.append(found_token)
        else:
            print(f"Failed to recover token at step {t}")
            break
            
    return decode(recovered_tokens)
```