from llm_config import get_crew_llm

llm = get_crew_llm()
print(llm.call("Responde numa frase: o que é um equilíbrio de Nash?"))