# BSPA-Ω: Brain-Inspired Predictive Cognitive Architecture
## A Unified State Machine for Lolo's Cognition

**Theoretical Foundation:**
The brain does not merely compute information; it dynamically decides what to attend to, what to ignore, what to remember, what to reconsider, what to learn, and what to forget.

Instead of a standard feedforward Transformer state $h_t = f(x_t)$, Lolo operates on a dynamic cognitive state tuple:
$$ Z_t = (E_t, \Pi_t, U_t, N_t, D_t, M_t, P_t, C_t, W_t) $$

Where:
*   $E_t$ = Prediction Error (Surprise)
*   $\Pi_t$ = Precision (Reliability/Confidence in the error)
*   $U_t$ = Uncertainty
*   $N_t$ = Novelty / Arousal
*   $D_t$ = Neuromodulatory Drive (Learning rate scaling)
*   $M_t$ = Memory State (Episodic + Semantic)
*   $P_t$ = Meta-Plasticity (How easily weights should change)
*   $C_t$ = Dynamic Compute Budget (Passes/Depth)
*   $W_t$ = Working Memory (Current goals/context)

### Core Loop
$$ \text{Predict} \rightarrow \text{Sense} \rightarrow \text{Compare} \rightarrow \text{Estimate Precision} \rightarrow \text{Select} \rightarrow \text{Think} \rightarrow \text{Retrieve} \rightarrow \text{Learn} \rightarrow \text{Consolidate} \rightarrow \text{Forget} \rightarrow \text{Predict Again} $$

### Key Innovations over Base BSPA:
1. **Precision-Weighted Error:** Error magnitude alone does not dictate learning. $Importance = Error \times Precision \times Relevance$.
2. **Dynamic Compute (Cognitive Budget):** Easy tokens get 1 pass. Highly surprising/important tokens get multiple recurrent reasoning passes.
3. **Episodic to Semantic Pipeline (Wake/Sleep):** Memories form as episodic instances. During offline "SLEEP" phases, high-value memories are replayed and consolidated into permanent semantic weights.
4. **Reconsolidation:** Retrieving a memory makes it labile. Old beliefs + new evidence = revised memory.
5. **Meta-Plasticity:** The network learns *how* to learn. Weights are governed by a dynamic plasticity state $P_i(t+1)$, acting as synaptic-level learning-to-learn.

### Implementation Tiers
**Level A (Core Implementation - computationally viable):**
Prediction + Prediction Error + Precision + Dynamic Attention + Working Memory + Episodic Memory + Consolidation + Replay + Reconsolidation + Forgetting + Sparse Activation + Homeostasis + Meta-plasticity.

**Level B (Experimental Modules):**
Phase Coordination + Inhibitory Competition + Neuromodulatory Controllers + Dynamic Depth + Global Workspace + Pattern Separation/Completion.

**Level C (Out of Scope / Purely Biological):**
Ion channels, actual neurotransmitter chemistry, full glial biochemistry, whole connectome simulation.

---
*Framework conceived by Labony Sur (2026).*
