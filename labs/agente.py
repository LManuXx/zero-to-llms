# El bucle de un agente, con un "modelo" de mentira para verlo funcionar | An agent loop, with a fake "model" so you can watch it work
import json, math

HERRAMIENTAS = {  # lo que el modelo puede pedir | what the model may request
    "calculadora": lambda args: str(eval(args["expr"], {"__builtins__": {}}, vars(math))),
    "buscar": lambda args: {"habitantes madrid": "3,4 millones (2024)"}.get(args["q"], "sin resultados"),
}

def modelo(mensajes):
    # Sustituye esto por una llamada real a un LLM con "tools" | Replace this with a real LLM call with "tools"
    ultimo = mensajes[-1]
    if ultimo["rol"] == "usuario":
        return {"herramienta": "buscar", "args": {"q": "habitantes madrid"}}
    if ultimo["rol"] == "herramienta" and len(mensajes) == 3:
        return {"herramienta": "calculadora", "args": {"expr": "3.4e6 / 604.3"}}
    return {"respuesta": f"Unos {float(ultimo['contenido']):.0f} habitantes por km²."}

mensajes = [{"rol": "sistema", "contenido": "Usa herramientas si hace falta."},
            {"rol": "usuario", "contenido": "¿Densidad de Madrid? Superficie: 604,3 km²."}]
for paso in range(5):  # límite de pasos: un agente sin límite puede no parar nunca | step limit: an unbounded agent may never stop
    salida = modelo(mensajes)
    if "respuesta" in salida:
        print("final:", salida["respuesta"]); break
    resultado = HERRAMIENTAS[salida["herramienta"]](salida["args"])
    print("tool:", json.dumps(salida, ensure_ascii=False), "->", resultado)
    mensajes.append({"rol": "herramienta", "contenido": resultado})
