import math
import torch
import torch.nn as nn
import pennylane as qml

noise=0.1
mcm_layers={0}
num_q=6
num_layers=3
meas_qubits=[num_q-1]
qcirc = qml.device("default.mixed", wires=num_q + len(meas_qubits)*len(mcm_layers))

@qml.qnode(qcirc, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(num_q), rotation="Y")
    for layer in range(weights.shape[0]):
        if layer in mcm_layers:
            for i in meas_qubits:
                m = qml.measure(i, reset=True)
                qml.cond(m, qml.PauliX)(wires=(i+1)%num_q)
                qml.cond(m, qml.PauliX)(wires=(i-1)%num_q)
        qml.BasicEntanglerLayers(weights[layer: layer + 1], wires=range(num_q))
        for i in range(num_q):
            qml.DepolarizingChannel(noise, wires=i)

    return [qml.expval(qml.PauliZ(i)) for i in range(num_q)]

class HybridNN(nn.Module):
    def __init__(self):
        super(HybridNN, self).__init__()
        self.compressor = nn.Linear(64, num_q)
        self.quantum_layers = qml.qnn.TorchLayer(quantum_circuit, weight_shapes={"weights": (num_layers, num_q)})
        self.classical_layer = nn.Linear(num_q, 2)

    def forward(self, x):
        x = self.compressor(x)
        x=torch.tanh(x)*math.pi
        x=self.quantum_layers(x)
        return self.classical_layer(x)
