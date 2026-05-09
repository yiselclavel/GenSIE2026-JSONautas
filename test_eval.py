import json
from gensie.task import Task
from gensie.baseline import OfficialParticipant

participant = OfficialParticipant()
agent = participant.get_agent("grammar_cd")
task = Task.load("data/starter/cultural_entities_001.json")

print("Target schema:", task.target_schema)
result = agent.run(task, model="llama3.2:1b")
print("Agent result:", result)
