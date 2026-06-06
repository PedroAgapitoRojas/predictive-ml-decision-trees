from collections import deque

class SistemaProcesamientoFIFO:
    """Simula la cola de atención crediticia del banco usando PEPS / FIFO"""
    def __init__(self):
        self.cola_solicitudes = deque()

    def encolar_cliente(self, datos_cliente):
        """Agrega un cliente al final de la cola (Primero en Entrar)"""
        self.cola_solicitudes.append(datos_cliente)
        print(f"📥 Cliente ID {datos_cliente['id_cliente']} ingresó a la cola de espera bancaria.")

    def desencolar_cliente(self):
        """Atiende al cliente que está al inicio de la cola (Primero en Salir)"""
        if not self.cola_solicitudes:
            print("⚠️ La cola de solicitudes está vacía.")
            return None
        cliente_atendido = self.cola_solicitudes.popleft()
        print(f"📤 Procesando Solicitud del Cliente ID: {cliente_atendido['id_cliente']} bajo lógica FIFO.")
        return cliente_atendido

    def total_en_espera(self):
        return len(self.cola_solicitudes)
