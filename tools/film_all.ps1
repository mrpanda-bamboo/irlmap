# Records several scenes one after the other:  tools\film_all.ps1 "kl_pass,bs_fuel" [still]
param([string]$names, [string]$still = "")
foreach ($n in $names.Split(",")) {
  $a = @("tools\drivefilm.py", "cache\film\scenes.json", $n)
  if ($still) { $a += $still }
  & "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" $a
}
Set-Content "$env:TEMP\irlmap_film\done.txt" $names
