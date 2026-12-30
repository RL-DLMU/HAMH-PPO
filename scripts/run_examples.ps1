# Example Windows launcher: HAMHRec and original HAMH-PPO on mydata4x4, seed 1.
# Set NGPU=0 (or 1) before running. Requires data/raw_data/.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path 'data/raw_data')) {
    throw 'data/raw_data was not found. Restore the raw CityFlow data first (see data/README.md).'
}
$ngpu = if ($env:NGPU) { $env:NGPU } else { '0' }
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 `
  --prefix HAMHREC300_mydata_s1 --seed 1 --ngpu $ngpu --debug False
python run.py -a hamhppo300 -w cityflow -n cityflow_mydata4x4 `
  --prefix HAMH300_mydata_s1 --seed 1 --ngpu $ngpu --debug False
