import numpy as np

e = np.load("vca.npy")
print("shape:", e.shape)
print("min:", e.min())
print("max:", e.max())
print("mean:", e.mean())
print("dtype:", e.dtype)
print(e)

# Also check endmembers saved during training
try:
    em = np.load("endmembers.npy")
    print("\nendmembers.npy shape:", em.shape)
    print("endmembers min:", em.min())
    print("endmembers max:", em.max())
    print("endmembers mean:", em.mean())
except:
    print("No endmembers.npy found")
