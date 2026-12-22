# Adaptive Curricula for Safety-Filtered Robot Navigation

**CS 138 · Jiyeon Byun and Siddharth Anilkumar Bhurat · 5 minutes**

[PowerPoint](presentation.pptx) · [Keynote](presentation.key) · [Slide PDF](presentation.pdf)

*Times are cumulative. Italics indicate presentation cues.*

## 1. Adaptive curricula for safety-filtered robot navigation · 0:00–0:20

*Trace the path to the orange star.*

This robot reached its goal in 101 steps while avoiding ten obstacles. The dotted rings mark the clearance it had to maintain. We asked whether the corrections a robot needs along the way can tell us what it should practice next.

## 2. Can safety feedback guide practice? · 0:20–0:45

*Point to the boundary in the illustration.*

A control barrier function, or CBF, defines a safe region. Here the safe region is inside the circle. For our robot, it’s outside each obstacle’s buffer. The filter corrects risky velocities, but motion noise can still push the robot too close. Safe success requires reaching the goal within a thousand steps while maintaining 0.3 units of clearance.

## 3. Three approaches to safety in robot learning · 0:45–1:05

*Move from left to right across the three papers.*

Yang and colleagues use filter feedback to train a policy. Cohen and colleagues study safety with simplified robot models. Brunke and colleagues explain why rewarding safe behavior alone cannot guarantee safety. We build on Yang’s approach by using filter feedback to select training tasks.

## 4. How the safety filter feeds the curriculum · 1:05–1:35

*Follow the policy action through the filter.*

The policy proposes a velocity. The filter corrects it when necessary. All three methods use proximal policy optimization, or PPO, with the same reward and an imitation loss that encourages the policy to reproduce the corrected action.

We record how often the original action violates a constraint, how severe the violation is, and how much the filter intervenes. The adaptive curriculum uses those three signals.

## 5. Only the task sampler changes · 1:35–2:15

*Point to the three rows, then compare the two columns.*

We divide continuous difficulty into nine bins, three per tier. Uniform sampling gives every bin an equal chance. The fixed curriculum starts entirely on easy tasks and changes the mix every fifth of training.

The adaptive curriculum makes two decisions. After each PPO update, bins with more safety problems get more practice within their tier. Every hundred thousand steps, we also check whether the robot is ready for harder tasks. Two consecutive reviews must pass safety checks, and their combined results must show enough progress and safe finishes with few timeouts.

## 6. Why do all three curves shift near 256k steps? · 2:15–2:45

*Point to the dotted line, especially in the reward panel.*

All three methods show a shift near 256 thousand steps. That’s when the 256 parallel environments first reach the thousand-step limit together. Every run recorded more episode endings and higher reward at that update. No curriculum stage changed. Simultaneous resets could give stalled robots fresh opportunities to make progress. The logs group all endings together, so this remains a hypothesis.

## 7. Uniform sampling led during training · 2:45–3:20

*Follow the curves from left to right, then point to the scores.*

Training rewards depend on the tasks sampled. To compare policies fairly, we tested them on the same held-out layouts at thirteen checkpoints. We divided the area under each safe-success curve by the training interval. That gives the average performance over training, weighted by steps.

Across ten matched seeds, uniform led at 51 percent. Adaptive scored 47 percent, almost seven points ahead of fixed but about four behind uniform.

## 8. No clear winner at the final checkpoint · 3:20–3:55

*Point to the zero line, then the filter-off results below.*

We tested each final policy on six hundred held-out episodes per filter setting. With the filter on, fixed finished highest at about 65 percent, followed by uniform at 63 and adaptive at 62.

Each line shows a confidence interval for a paired difference across seeds. All cross zero, so we have no clear final winner. Removing the filter dropped every method to around 44 percent. All three still benefited from correction.

## 9. Timeouts were more common than collisions · 3:55–4:25

*Point to the last column, then the bottom trajectory.*

With filtering, fewer than two percent of held-out episodes ended in collisions, but more than a quarter timed out. In this separate example, adaptive found a detour in 186 steps while both baselines timed out. That single success doesn’t establish an overall advantage. It illustrates the challenge of making progress while keeping a safe distance.

## 10. Uniform led during training. Final scores overlapped. · 4:25–5:00

*Compare the hard-task shares and pause before the takeaway.*

Uniform drew hard tasks one third of the time, yet they consumed 42 percent of training steps because they lasted longer. Adaptive spent only 24 percent there. That could help explain uniform’s lead.

Next, we’d match hard-task exposure and vary when it begins. We’d also test whether stalled progress identifies problems that filter corrections miss.

Adaptive improved on fixed during training. Uniform remained the strongest baseline, and no method clearly won at the end.
