YT = [
(3, "how many frames a clip gives",
 "Features are cut from overlapping windows. With a window of `win` samples moved `hop` samples at a time, a clip of n samples gives 1 + (n − win) // hop frames. Complete `n_frames`.",
'''def n_frames(n, win, hop):
    return ...

print(n_frames(8000, 200, 80), n_frames(16000, 400, 160))''',
'''try:
    a = (n_frames(8000, 200, 80), n_frames(16000, 400, 160), n_frames(8000, 256, 128))
    if a == (98, 98, 61):
        print("Right: 98 frames either way. 25 ms windows every 10 ms are 200 and 80 samples at 8 kHz, or 400 and 160 at 16 kHz, so one second gives about 100 frames whatever the recording rate.")
    else:
        print(f"Not yet: got {a}, expected (98, 98). Return 1 + (n - win) // hop.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 1 + (n - win) // hop.")''',
'''def n_frames(n, win, hop):
    return 1 + (n - win) // hop'''),
(13, "greedy CTC decoding",
 "A CTC model gives, for every frame, a chance for each symbol. Complete `greedy_decode`: take the likeliest symbol in each frame, then collapse the path.",
'''def greedy_decode(probs, alphabet):
    """probs: frames x symbols; alphabet: a string with '-' for the blank."""
    path = ...                       # the likeliest symbol of each frame, joined into a string
    return ctc_collapse(path)

pr = np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
print(greedy_decode(pr, "-ab"))''',
'''try:
    pr = np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8]]); a = greedy_decode(pr, "-ab")
    pr2 = np.array([[0.1, 0.8, 0.1], [0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]); b = greedy_decode(pr2, "-ab")
    if a == "ab" and b == "aa":
        print("Right: 'aab' collapses to 'ab'. A blank between two a's keeps both, giving 'aa': that is what the blank is for.")
    else:
        print(f"Not yet: got {a!r} and {b!r}. path = ''.join(alphabet[i] for i in probs.argmax(1)).")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with ''.join(alphabet[i] for i in probs.argmax(1)).")''',
'''def greedy_decode(probs, alphabet):
    path = "".join(alphabet[i] for i in probs.argmax(1))
    return ctc_collapse(path)'''),
]
