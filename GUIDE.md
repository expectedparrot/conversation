# Conversation workflow guide

To study how participants respond to one another, define each participant as an EDSL Agent with its own traits. Decide who speaks first, the turn order, the opening context, and the stopping rule before running the discussion. Record which model speaks for each agent.

For a six-turn discussion, set up the two agents and the maximum in Python.

```python
from edsl import Agent, AgentList
from conversation import Conversation

panel = AgentList([Agent(name="Alice", traits={"role": "scientist"}),
                  Agent(name="Bob", traits={"role": "philosopher"})])
discussion = Conversation(agent_list=panel, max_turns=6, verbose=True)
```

Calling `discussion.converse()` runs an EDSL job for each turn. Review the transcript in order, checking that later speakers respond to earlier statements. Distinguish a participant’s assertion from an observation supported by the conversation.

[Package setup and reference](README.md)
