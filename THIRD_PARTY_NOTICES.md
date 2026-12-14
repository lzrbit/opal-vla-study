# Third-party components

This repository contains only our own code, scripts and report. It depends on the following projects, which are not
redistributed here and keep their own licenses:

| Component | Use | License |
|---|---|---|
| [OPAL](https://github.com/xingjian-bai/opal) (`opal-optimizer` 0.3.10, Bai, Liang, Teoh, Sitzmann) | the agent-in-the-loop optimizer under study, used unmodified | MIT |
| [openpi](https://github.com/Physical-Intelligence/openpi) π0.5 base checkpoint | the pretrained policy (weights not included) | see the openpi repository |
| [LeRobot](https://github.com/huggingface/lerobot) | π0.5 implementation, data format | Apache-2.0 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (`hf-libero`) | benchmark tasks and demonstrations (data not included) | MIT |
| [robosuite](https://github.com/ARISE-Initiative/robosuite), [MuJoCo](https://github.com/google-deepmind/mujoco) | simulation | MIT, Apache-2.0 |
| [PEFT](https://github.com/huggingface/peft) | LoRA | Apache-2.0 |

The agents were Claude Code (claude-opus-5-5) and Codex (gpt-6-astra), run through the OPAL package's own backends.
Their replies are part of the dataset release.
