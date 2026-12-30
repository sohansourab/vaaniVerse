param(
    [ValidateSet("on", "off", "status")]
    [string]$Action = "status"
)

$ProjectDir   = "C:\Users\sohansourab27\Downloads\vaaniVerse"
$DeployScript = "scripts/deploy_v2.py"
$TunnelName   = "vaaniverse"

function Test-Port($Port) {
    try {
        $client = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
        $client.Close()
        return $true
    } catch {
        return $false
    }
}

function Test-OllamaReady {
    try {
        $res = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($res.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Wait-ForOllama($TimeoutSec = 150) {
    Write-Host "Waiting for Ollama GPU discovery & /api/tags (200 OK)..." -NoNewline
    for ($i = 0; $i -lt $TimeoutSec; $i++) {
        if (Test-OllamaReady) {
            Write-Host " ready!" -ForegroundColor Green
            return $true
        }
        Start-Sleep -Seconds 1
        Write-Host "." -NoNewline
    }
    Write-Host " timed out!" -ForegroundColor Red
    return $false
}

function Wait-ForPort($Port, $Name, $TimeoutSec = 90) {
    Write-Host "Waiting for $Name on port $Port..." -NoNewline
    for ($i = 0; $i -lt $TimeoutSec; $i++) {
        if (Test-Port $Port) {
            Write-Host " ready!" -ForegroundColor Green
            return $true
        }
        Start-Sleep -Seconds 1
        Write-Host "." -NoNewline
    }
    Write-Host " timed out!" -ForegroundColor Red
    return $false
}

function Show-Status {
    $ollamaUp = Test-OllamaReady
    $appUp    = Test-Port 8080
    $tunnelUp = [bool](Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue)

    Write-Host "Ollama (11434 API):  " -NoNewline; Write-Host $(if ($ollamaUp) { "ON" } else { "OFF" }) -ForegroundColor $(if ($ollamaUp) { "Green" } else { "DarkGray" })
    Write-Host "VaaniVerse (8080):   " -NoNewline; Write-Host $(if ($appUp)    { "ON" } else { "OFF" }) -ForegroundColor $(if ($appUp)    { "Green" } else { "DarkGray" })
    Write-Host "Cloudflare Tunnel:   " -NoNewline; Write-Host $(if ($tunnelUp) { "ON" } else { "OFF" }) -ForegroundColor $(if ($tunnelUp) { "Green" } else { "DarkGray" })
}

if ($Action -eq "status") {
    Show-Status
    exit 0
}

if ($Action -eq "on") {
    # 1. Start Ollama and wait until /api/tags returns 200 OK (after GPU discovery)
    if (-not (Test-OllamaReady)) {
        if (-not (Test-Port 11434)) {
            Write-Host "Starting Ollama..." -ForegroundColor Cyan
            Start-Process powershell -ArgumentList "-NoExit", "-Command", "ollama serve" -WindowStyle Minimized
        } else {
            Write-Host "Ollama is already starting up..." -ForegroundColor Yellow
        }
        if (-not (Wait-ForOllama 150)) { exit 1 }
    } else {
        Write-Host "Ollama is already ready." -ForegroundColor Yellow
    }

    # 2. Start VaaniVerse backend/frontend
    if (-not (Test-Port 8080)) {
        Write-Host "Starting VaaniVerse..." -ForegroundColor Cyan
        $appCmd = "`$env:V2_SESSION_ISOLATION='on'; `$env:V2_PUBLIC_DEMO='on'; & '.\.venv\Scripts\python.exe' $DeployScript native"
        Start-Process powershell -WorkingDirectory $ProjectDir -ArgumentList "-NoExit", "-Command", $appCmd -WindowStyle Minimized
        if (-not (Wait-ForPort 8080 "VaaniVerse" 90)) { exit 1 }
    } else {
        Write-Host "VaaniVerse is already running." -ForegroundColor Yellow
    }

    # 3. Start Cloudflare Tunnel
    if (-not (Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue)) {
        Write-Host "Starting Cloudflare Tunnel ($TunnelName)..." -ForegroundColor Cyan
        Start-Process powershell -ArgumentList "-NoExit", "-Command", "cloudflared tunnel run --url http://127.0.0.1:8080 $TunnelName" -WindowStyle Minimized
        Start-Sleep -Seconds 2
    } else {
        Write-Host "Cloudflare Tunnel is already running." -ForegroundColor Yellow
    }

    Write-Host "`nAll services are ON!" -ForegroundColor Green
    Show-Status
    exit 0
}

if ($Action -eq "off") {
    Write-Host "Stopping VaaniVerse stack..." -ForegroundColor Cyan

    Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue | Stop-Process -Force

    Get-NetTCPConnection -LocalPort 8080 -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique |
        ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }

    Get-Process -Name "ollama" -ErrorAction SilentlyContinue | Stop-Process -Force

    Start-Sleep -Seconds 1
    Show-Status
    Write-Host "`nAll services are OFF." -ForegroundColor Green
    exit 0
}
