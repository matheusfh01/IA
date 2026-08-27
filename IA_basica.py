import torch
import torch.nn as nn


class MFHIA(nn.Module):

    def __init__(self):
        super().__init__()

        self.rede = nn.Sequential(
            nn.Linear(1, 20),
            nn.ReLU(),
            nn.Linear(20, 1),

        )

    def forward(self, x):
        return self.rede(x)


ia = MFHIA()

entradas = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

respostas = torch.tensor([
    [3.0],
    [6.0],
    [9.0],
    [12.0],
    [15.0]
])

error000 = nn.MSELoss()

otimm = torch.optim.SGD(
    ia.parameters(),
    lr=0.01
)

for epoca in range(1000):

    previsao = ia(entradas)

    erro = error000(previsao, respostas)

    otimm.zero_grad()

    erro.backward()

    otimm.step()

pergunta = float(input("insira um numero:"))
entrada = torch.tensor([[pergunta]])
resultado = ia(entrada)

print(resultado)