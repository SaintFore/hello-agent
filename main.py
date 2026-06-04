from samples.re_act import ReActAgent
from samples.plan_solve import PlanAndSolveAgent
from samples.reflection import ReflectionAgent
from tools.tool_executor import ToolExecutor
from core.hello_agent import HelloAgentsLLM
from tools.search import search


def react(question: str, llm_client: HelloAgentsLLM):
    tool_executor = ToolExecutor()
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTool("Search", search_description, search)
    print("\n--- 可用的工具 ---")
    print(tool_executor.getAvailableTools())

    react_agent = ReActAgent(llm_client, tool_executor)
    react_agent.run(question)


def plan_and_solve(question: str, llm_client: HelloAgentsLLM):
    pas = PlanAndSolveAgent(llm_client)
    pas.run(question)


def reflection_agent(question: str, llm_client: HelloAgentsLLM):
    refa = ReflectionAgent(llm_client)
    refa.run(question)


if __name__ == "__main__":
    llm_client = HelloAgentsLLM()

    question = input("输入问题\n")

    types = input("请输入类型: \n1. react\n2. plan and solve\n3. reflection\n")

    try:
        types = int(types)
    except ValueError:
        print("输入错误")
        exit(1)

    if types == 1:
        react(question, llm_client)
    elif types == 2:
        plan_and_solve(question, llm_client)
    elif types == 3:
        reflection_agent(question, llm_client)
    else:
        print("输入错误！")
