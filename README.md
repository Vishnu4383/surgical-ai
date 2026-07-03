# Laparoscopy Surgical Phase Recognition and Surgical Tool Identification and Localization using Deep Learning.

<u>I have documented my learning and building journey of this project from day one.</u>

## Tech Stack

- **Backend:** Python (managed with uv), FastAPI
- **Frontend:** React with TailwindCSS and shadcn/ui
- **Deep Learning and AI:** PyTorch, pandas, numpy, scikit-learn

## Notes

- What is MTL: Multi Task Learning is a way to use the same model/close enough models to perform different yet similar tasks belonging to the same overarching domain. This saves compute and time, as opposed to having two completely different models and only taking the final results for inference from both.

- Researching Hard vs Soft parameter sharing: 
    - Hard is when there's a dedicated backbone where general shared features are learnt and towards the end, two branches, each handling a specific task forks. The tasks are forced to use the same understanding and representation of the input.
    - Soft is when two separate models are built, but they are encouraged to have close parameter values by penalizing distance, almost like tying a rubber band between the corresponding parameter values to guide them towards being similar, through regularization. They have separate backbones. They have the freedom to drift, but but are encouraged to be similar.

- Homoscedastic Uncertainty Weighting is a method to prevent two slightly different tasks from competing. If losses from each task are simply added up, one with chaotic gradients or larger loss values can dominate another, leading to one task performing very well, and the model not focusing on the other at all. To combat this, tasks with higher uncertainty are given lower weights. So, the more sure, easier task is managed and perfected, while smaller gradient weight to the more uncertain task. Once the easier task is perfected, the uncertain/noisy task is taken up and focused more. This technique was introduced and explained in Reference [1].

- Temporal modelling: The second task in this application is to segment the continuous surgery video into phases, such as Exposure, Dissection, Hemostasis, Closure. The two most popular architectures are the Gated Recurrent Unit (GRU) or Long Short Term Memory networks (LSTM) as both are quite similar, and the Transformer. But each have their own share of cons. While the former (GRU/LSTM) have the curse of vanishing gradients leading to loss of long-term dependencies, the Transformers bring in costly computing needs because of attention, usually O(T^2) where T represents the frame count. 
- Another important guardrail in such surgical assistants is the process of causal masking. It is the process by which the model isn't allowed to cheat during training by peeking to frames of the future while predicting (t+1, t+2, etc.) and is encouraged to only use the frames availble from the past and present. This is because, while training might have future frames, real world conditions feed live video to the model where real time data is required and future frames aren't possible, so the model that cheated will perform very badly.

- First idea: A Hierarchical Multi Task Learning architecture, with a shared backbone of a 2D encoder, using a ResNet.
    - This will split immediately into the first head, which is an object detection algorithm (spatial), something Anchor free, a version of the YOLO algorithm. This is expected to output bounding boxes as well as the predicted tool id. 
    - Then, the later layers shift the parameters to favor surgical phase detection, which will be an ensemble approach using an inner local transformer, attending only within a small window to prevent compute explosion. The results of the transformer will be pooled and sent to a global GRU, to preserve global context. This is a hybrid approach aimed at bridging key drawbacks of standalone methods. For example, a transformer alone will be highly accurate, but given the limited computational resources I possess, it is not feasible. Meanwhile, a sliding window transformer will be good at accuracy as well as being lightweight in terms of compute. But beyond the window, global context is lost. Using a GRU or an LSTM alone brings the classic issue of vanishing gradients. Here, the local transformer preserves accuracy and won't require immense compute, while the GRU will solve the problem of loss of global context. Finally, the phase of surgery is predicted. 

## References

- [1] Kendall, Gal, and Cipolla: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"