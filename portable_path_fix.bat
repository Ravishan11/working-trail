@echo off
rem Internal helper: repair Python embeddable search path for project imports.
set "PYPTH=%~dp0python\python312._pth"
if exist "%PYPTH%" powershell -NoProfile -ExecutionPolicy Bypass -Command "$p='%PYPTH%'; $lines=@(Get-Content $p); if(-not ($lines -contains '..')) { $out=@(); $inserted=$false; foreach($line in $lines){ if((-not $inserted) -and ($line -eq '.')){ $out += $line; $out += '..'; $inserted=$true } else { $out += $line } }; if(-not $inserted){ $out += '..' }; $out=$out -replace '^#import site$','import site'; Set-Content -Encoding ASCII -Path $p -Value $out }" >nul 2>&1
