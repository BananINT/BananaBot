# Philosophy

The harness gives the model a capable environment and accurate information, then gets out of the way. The model decides.

## What the harness is for

- **Access**: a few general tools, such as a shell, files, the web and sending a file.
- **Boundaries**: security, approvals and spending limits, enforced openly. These aren't help, and they stay.
- **Truth**: say exactly what happened and why. An error names the real cause, and a cut or filtered result says what is missing.

Choosing for the model is not on the list: no text that tells it which tool to pick, no tool taken away because it seems stuck, no page trimmed to what it probably wanted.

## Before adding something

1. **What stopped the model?** Read what it tried first. If its choice was sensible and the harness blocked it, fix the block.
2. **Is it general?** A feature that only helps the request that failed will need a sibling for the next one.
3. **Is it true with every setting?** Text shown to the model must not name a tool that is switched off or a limit that isn't there.
4. **Does it hold on other requests?** Wording adjusted until one prompt passes shows only that this prompt passes.

If the model still chooses badly with good access and accurate information, the answer is a better model. Help meant for small models is a setting of its own, like **Short tool list**, not the design everyone gets.

## Where this comes from

In December 2026 the bot was asked for the logos of about 25 student clubs, from a website and a shared Drive folder, and returned 2. The same request was then replayed on Kilo's free router:

| Harness | Sandbox network | Runs that delivered |
|---|---|---|
| Original | unavailable | 0 of 2 |
| New tools, with hints on which to use | refused | 8 of 8 |
| New tools, no hints | refused | 2 of 8 |
| New tools, no hints, refusal explained accurately | refused | 4 of 8 |
| Original | open | 3 of 6 |
| New tools, no hints, refusal explained accurately | open | 7 of 7 |

- **The model's first idea was right.** It wanted to download the files with `curl`. The network approval blocked it, and the hints only steered it around our own restriction. The network is now open by default.
- **A special tool made up for a missing permission.** `attach_images` was never used once the network was open.
- **Missing information can't be worked around.** Drive folders used to reach the model as names without links. Listing the links is what gave it the high-resolution files.
- **A wrong error costs the whole task.** `attach_file` said that files in `/tmp` "can't be read, or don't exist", when it only looks in the workspace. In one run it was then disabled after two failures, with 29 files left to send.

These are small numbers, from one request and a router that switches between models. Cut-off runs are left out.

## Not there yet

- `attach_file` can't send files from outside the workspace, and doesn't say that this is why.
- `WebFetch` treats its `prompt` as a keyword filter. In these runs, 18 of 22 reads with a prompt returned under 700 characters of a page of about 10,600.
- The tool guard disables most tools after two failures, even when the two calls were different.
- The prompt tells the model when to search, remember and plan.
- `attach_images` only takes pictures; one tool should send any file.
