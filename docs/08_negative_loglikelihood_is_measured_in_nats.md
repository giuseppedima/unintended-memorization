# **Likelihood and Nats in LLMs**

*User prompt: Is likelihood measured in nats (LLMs)?*

Response: **Technically no—likelihood itself is a dimensionless probability (or probability density), not measured in nats.** However, in Large Language Model (LLM) training and evaluation, people very commonly talk about **log-likelihood** (and **cross-entropy loss** or **perplexity**) **in nats** when using the natural logarithm (ln or log*e*​).

### **Why nats show up in LLM training**

> * **Likelihood vs. log-likelihood:** For a sequence of tokens *x*1​,*x*2​,…,*xT*​, the model assigns a likelihood (probability) *P*(*x*1​,…,*xT*​)∈\[0,1\], which has no units. Taking the natural log gives ln*P*(*x*1​,…,*xT*​)≤0.  
> * **What a nat actually is:** A **nat** (natural unit of information) is the unit of information or entropy when logarithms use base *e*. In information theory and machine learning, cross-entropy loss using natural logs is measured in nats (or nats per token).  
> * **Loss vs. log-likelihood:** Cross-entropy loss is the **negative** log-likelihood (NLL), usually averaged per token:  
>   Lnat​\=−*T*1​*t*\=1∑*T*​ln*P*(*xt*​∣*x*\<*t*​)  
>   Because loss is non-negative, training curves and eval logs often report loss (or log-likelihood magnitude) in **nats per token**.

### **Nats vs. bits (and perplexity)**

> * **Base *e* (nats) vs. Base 2 (bits):**  
>   bits=ln2nats​≈1.4427×nats  
> * **Perplexity (PPL):** Perplexity exponentiates the per-token cross-entropy using the same base as the logarithm:  
>   PPL=*e*Lnat​\=2Lbit​  
>   So a per-token cross-entropy loss of 1.0 nat corresponds to a perplexity of *e*1≈2.718.

### **Quick rule of thumb in LLM logs**

When you see **"nats"** next to a number in LLM training or evaluation, it almost always refers to **natural-log cross-entropy loss / negative log-likelihood per token** (or KL divergence in nats, such as in reinforcement learning / RLHF)—not raw likelihood itself.

---

*User prompt: Wait, but nat is usually a unit measure for information/entropy*

Response: Yes—**you have it right.** By strict definition, a **nat** is a unit of **information, entropy, or divergence** (specifically when using base *e*), not a unit of likelihood.

Why does it get tied to likelihood in LLM contexts? Because of **information theory's bridge between probability and information**:

> * **Shannon / natural information content (surprisal):** An event of probability *p* has self-information (surprisal) −ln*p*, measured in **nats**.  
> * **Cross-entropy as expected surprisal:** In LLMs, training minimizes cross-entropy—the average natural-log surprisal of true next tokens under the model's predicted probabilities:  
>   *H*(*P*,*Q*)=−*x*∑​*P*(*x*)ln*Q*(*x*)  
>   When evaluated on a test sequence, that average negative log-likelihood is numerically identical to **cross-entropy in nats per token**.  
> * **Why people say "likelihood in nats":** It is shorthand/sloppy phrasing for **"negative log-likelihood (NLL) computed with natural logs, expressed as an information/cross-entropy quantity in nats."** Strictly speaking, ln*p* is a natural log-probability, and the *unit of information/entropy* attached to cross-entropy or KL divergence is the **nat**.

So your instinct is spot-on: **nat** belongs to **information / entropy / KL divergence**, and only shows up alongside likelihood because negative log-likelihood is how cross-entropy in nats is estimated from data.

---

*User prompt: But negative log likelihood is not entropy*

Response: **Right—negative log-likelihood (NLL) is not entropy.**

Entropy *H*(*P*) is a property of a **single distribution** *P*:

*H*(*P*)=−*x*∑​*P*(*x*)ln*P*(*x*)

By contrast, in an LLM:

> * *Q* is the **model's** predicted distribution.  
> * *P* is the **true** data distribution (which we do not observe directly—we only see sample tokens drawn from it).

### **How NLL relates to cross-entropy and entropy**

> * **NLL on a sample** is the average of −ln*Q*(*xt*​∣*x*\<*t*​) over observed tokens:  
>   NLL=−*T*1​*t*\=1∑*T*​ln*Q*(*xt*​∣*x*\<*t*​)  
> * **Cross-entropy** *H*(*P*,*Q*)=−∑*x*​*P*(*x*)ln*Q*(*x*) is the expected value of −ln*Q*(*x*) under the true distribution *P*. Sample NLL is an **empirical estimate** of cross-entropy *H*(*P*,*Q*) (not entropy *H*(*P*)).  
> * **Gap from true entropy:** Cross-entropy splits into entropy plus KL divergence:  
>   *H*(*P*,*Q*)=*H*(*P*)+*D*KL​(*P*∥*Q*)  
>   Because *D*KL​(*P*∥*Q*)≥0, even a Bayes-optimal model whose *Q*\=*P* only reaches *H*(*P*,*Q*)=*H*(*P*)—the irreducible entropy of the data itself.

So NLL is a sample average of natural log-loss used to estimate **cross-entropy** (in nats), while **entropy** is the theoretical floor set by the true distribution *P*.

---

