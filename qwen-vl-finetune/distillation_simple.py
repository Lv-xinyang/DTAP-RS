"""
Simplified demonstration of Teacher's knowledge distillation.

Shows how Teacher learns correct and alternative answers through:
1. Pre-trained knowledge (world knowledge)
2. Complete visual features (all 220 tokens)
3. Language reasoning (LLM capabilities)
"""

import torch
import torch.nn.functional as F


def main():
    print("=" * 80)
    print("HOW TEACHER LEARNS CORRECT AND ALTERNATIVE ANSWERS")
    print("=" * 80)

    # Simulated example
    # Question: "What color is the circle?"
    # Image: A red circle on a table

    # Teacher's logits (reflecting internal knowledge)
    # These scores come from: pre-training + current visual + language context
    tokens = ["red", "circle", "round", "color", "apple", "ball"]
    logits = torch.tensor([12.5, 10.2, 9.8, 9.5, 8.2, 8.0])

    print("\n[1] TEACHER'S INTERNAL LOGITS (Raw Confidence Scores)")
    print("-" * 80)
    for token, logit in zip(tokens, logits):
        print(f"  {token:10s}: {logit:6.2f}", end="")

        # Explain WHY this score is high
        if token == "red":
            print("  <- Correct: Direct visual match (color feature)")
        elif token == "circle":
            print("  <- Related: Shape in question + visible")
        elif token == "round":
            print("  <- Related: Adjective for circle")
        elif token == "color":
            print("  <- Context: Question keyword")
        elif token in ["apple", "ball"]:
            print("  <- Inference: Red circular object")
        else:
            print()

    print("\n[2] WHERE DO THESE SCORES COME FROM?")
    print("-" * 80)
    print("""
Teacher's Knowledge Sources:
  A) Pre-training (Unseen by us):
     - Learned from billions of image-text pairs
     - Knows "red" is a color, "circle" is a shape
     - Knows apples/balls can be red and circular

  B) Complete Visual Features (220 tokens):
     - token_0-50: Edge detection (circular contour)
     - token_51-100: Color regions (red pixels)
     - token_101-150: Texture (smooth surface)
     - token_151-220: Context (table, lighting, shadows)

  C) Language Reasoning (LLM):
     - Understands question asks for COLOR
     - Knows "red", "blue", "white" are color candidates
     - Ranks candidates by visual evidence
    """)

    print("\n[3] TEMPERATURE SCALING REVEALS DARK KNOWLEDGE")
    print("-" * 80)

    for T in [1.0, 2.0]:
        probs = F.softmax(logits / T, dim=0) * 100

        print(f"\nTemperature T={T:.1f}:")
        for token, prob in zip(tokens, probs):
            bar = "█" * int(prob / 5)
            print(f"  {token:10s}: {prob:5.1f}% {bar}")

    print("""
Comparison:
  T=1.0: Very sharp, dominated by "red" (80%)
        -> Only clear signal: "red is correct"
        -> Loses: relative importance of alternatives

  T=2.0: Balanced, distributes probability
        -> Clear signal: "red is most likely"
        -> Also clear: "circle/round are important"
        -> This is "Dark Knowledge"!
    """)

    print("\n[4] WHAT STUDENT LEARNS FROM TEACHER")
    print("-" * 80)

    # Student with sparse visual (110 tokens)
    student_logits_ce = torch.tensor([10.0, 2.0, 1.5, 1.0, 0.5, 0.3])
    student_ce_probs = F.softmax(student_logits_ce, dim=0) * 100

    # Student after distillation (CE + KL)
    student_logits_distilled = torch.tensor([11.5, 8.5, 7.8, 7.0, 5.5, 5.0])
    student_distilled_probs = F.softmax(student_logits_distilled / 2.0, dim=0) * 100

    teacher_probs = F.softmax(logits / 2.0, dim=0) * 100

    print(f"{'Token':<10} {'Teacher':>12} {'Student(CE)':>15} {'Student(KL)':>14}")
    print("-" * 80)

    for token, t_prob, s_ce, s_kl in zip(tokens, teacher_probs, student_ce_probs, student_distilled_probs):
        print(f"{token:<10} {t_prob:>11.1f}% {s_ce:>15.1f}% {s_kl:>14.1f}%")

    print("""
Analysis:
  Student(CE):
    - Very sharp (97% on "red")
    - Misses relationships between concepts
    - Overconfident despite sparse information

  Student(KL):
    - Matches teacher's distribution
    - Learns that "circle" (16%) and "round" (9%) are relevant
    - Compensates for missing visual tokens
    - More robust and generalizable

  Key Insight:
    Teacher doesn't just know "red" is correct.
    Teacher also knows "circle" and "round" are RELATED concepts.
    This relationship knowledge is transferred to Student via KL divergence.
    """)

    print("\n[5] PRACTICAL EXAMPLE: Why this matters")
    print("-" * 80)
    print("""
Scenario 1: Clear image
  Image: Bright red circle on white background
  Teacher (220 tokens):  "red" (70%), "circle" (15%)
  Student (110 tokens):   "red" (68%), "circle" (16%)  [via KL]
  -> Both work well

Scenario 2: Blurry image (challenging)
  Image: Faint red circle, poor lighting
  Teacher (220 tokens):  Still sees fine details in tokens 51-100
                        -> "red" (60%), "circle" (20%)
  Student (110 tokens):   Lost color details in pruning
                        -> Without KL: "circle" (90%) - WRONG!
                        -> With KL: "red" (55%), "circle" (22%) - CORRECT!
                        -> Learned from Teacher that color is important

Scenario 3: Ambiguous question
  Question: "What is this?" (not "What color?")
  Teacher (220 tokens):  "apple" (40%), "ball" (35%), "red" (20%)
  Student (110 tokens):   "apple" (38%), "ball" (36%), "red" (21%) [via KL]
  -> Captures the shift in question focus
    """)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
Teacher's Knowledge comes from:
  1. Pre-training (world knowledge)
  2. Complete visual features (all 220 tokens)
  3. Language reasoning (LLM)

Teacher transfers to Student:
  - Correct answer: "red" has highest probability
  - Related concepts: "circle"/"round" also important
  - Context reasoning: "apple"/"ball" as possible objects
  - Relative importance: Probability distribution shape

Student benefits:
  - Compensates for sparse visual tokens (50% pruning)
  - Learns to simulate complete reasoning
  - More robust to challenging examples
  - Better generalization
    """)

if __name__ == '__main__':
    main()
