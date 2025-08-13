import matplotlib.pyplot as plt

train_loss_RNN = [
    0.6643638080540198,
    0.6103930295867592,
    0.5792117559373731,
    0.5497157073093639,
    0.5237685405453931,
    0.5028895967153894,
    0.4866474150848144,
    0.47336499808356325,
    0.4621217263753453,
    0.4502429424062734,
]
test_loss_RNN = [
    0.6250735437870026,
    0.6280527514761155,
    0.5705551735785884,
    0.5491251242702663,
    0.5273522771759477,
    0.5169666148044841,
    0.505384211987256,
    0.49848390531810854,
    0.49993957928635846,
    0.4897997452725065,
]

train_loss_Transformer = [
    0.46946731209754944,
    0.3753904104232788,
    0.34471097588539124,
    0.3236435353755951,
    0.302787721157074,
    0.2860364019870758,
    0.27215757966041565,
    0.25835391879081726,
    0.24598917365074158,
    0.2323974072933197,
]
test_loss_Transformer = [
    0.38960230350494385,
    0.36158421635627747,
    0.34263476729393005,
    0.3390594720840454,
    0.35133031010627747,
    0.3322964310646057,
    0.32856443524360657,
    0.33936235308647156,
    0.33355477452278137,
    0.3538987338542938,
]

# Plotting for RNN
# plt.figure(figsize=(12, 6))
# plt.plot(range(len(train_loss_RNN)), train_loss_RNN, label="Train Loss RNN")
# plt.plot(range(len(test_loss_RNN)), test_loss_RNN, label="Test Loss RNN")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.title("RNN Training and Test Loss")
# plt.legend()
# plt.show()

# Plotting for Transformer
plt.figure(figsize=(12, 6))
plt.plot(
    range(len(train_loss_Transformer)),
    train_loss_Transformer,
    label="Train Loss Transformer",
)
plt.plot(
    range(len(test_loss_Transformer)),
    test_loss_Transformer,
    label="Test Loss Transformer",
)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Transformer Training and Test Loss")
plt.legend()
plt.show()
