# Working rules for this repository

Jiaxuan's standing rules for any session in this repository. They say how to work, not what to work on:
the task comes from the conversation, or from a plan file Jiaxuan points to.

## Before using a machine

- Tell Jiaxuan before starting any GPU run, however short. Re-analysing existing logs needs no notice.
- Check that the GPUs are idle first; other projects may be using them.
- Before pinning host RAM (KV offload tiers, pinned buffers, `/dev/shm`), look at the machine's total and free
  host RAM and size from that. Too much pinned memory can freeze a machine.
- `pgrep -f` / `pkill -f` match the shell that runs them and processes on other GPUs. Match narrowly, and do
  not put a launcher's process-name pattern in the command line that starts it.
- Take settings and numbers from what is measured on the machine in use, not from earlier reports.

## Experiments

- One variable at a time between the runs that are compared.
- Write the prediction before the run and do not rewrite it afterwards; put the outcome under it.
- Rerun a point that looks suspicious before building on it.
- Take a result apart first, state the claim after.

## Writing

- Chat with Jiaxuan in Chinese. Reports, plans, figures and code comments are in English unless told otherwise.
- Say "GPU memory" (显存) and "host RAM" (主机内存); never "DRAM".
- Plain words. Every number says what it was measured on and what it is compared with. No coined terms.
