for strength in (0.0, 0.5, 1.0):
    apply_adapter(strength)
    print(f"strength {strength}: drone loss {loss(DRONE):.3f}, Shakespeare loss {loss(SHAKE):.3f}")
    print("   ", repr(greedy("PILOT:\nIs the camera mount safe to fly?\n\nMECHANIC:\n", 60)))
apply_adapter(0.0)
print("switched off, the weights equal the base again:", all(np.array_equal(W[k], BASE[k]) for k in BASE))
