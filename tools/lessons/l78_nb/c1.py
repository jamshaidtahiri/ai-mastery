import json, random, time, sys
# Who may call which tool. A role belongs to a person; a task needs only some tools; acting tools also need a yes.
ROLES = {"viewer": {"log", "search", "parts"},
         "technician": {"log", "search", "parts", "calc", "set_param"},
         "lead": {"log", "search", "parts", "calc", "set_param", "order", "send"}}
ACTS = {"set_param", "order", "send"}                    # these change the world
TASK_NEEDS = {"read a fault": {"log", "calc", "parts"}, "change a limit": {"log", "set_param"}}
for role, tools in ROLES.items(): print(f"{role:<11}", sorted(tools))
