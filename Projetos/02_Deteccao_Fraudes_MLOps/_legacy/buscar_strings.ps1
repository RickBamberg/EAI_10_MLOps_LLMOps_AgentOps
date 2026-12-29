# ============================================
# ARQUIVO COM STRINGS PARA PESQUISA
# EXECUTAR: .\buscar_strings.ps1
# Criar a relação  de strings a serem buscadas no arquivo "lista.txt", um por linha.
# ============================================
$listaStrings = Get-Content "lista.txt"

# ============================================
# EXTENSÕES DE ARQUIVOS
# ============================================
$extensoes = @("*.py", "*.txt", "*.sql", "*.json", "*.md", "*.html", "*.js", "*.css")

# ============================================
# PASTAS IGNORADAS
# ============================================
$pastasIgnoradas = @(
    "\venv\",
    "\__pycache__\",
    "\node_modules\",
    "\.git\"
)

# ============================================
# ARQUIVO DE SAÍDA
# ============================================
$arquivoSaida = "result_lista.txt"

# Limpa resultado anterior
Clear-Content $arquivoSaida -ErrorAction SilentlyContinue

# ============================================
# PROCESSAMENTO
# ============================================
$resultados = foreach ($ext in $extensoes) {

    Get-ChildItem -Recurse -File -Filter $ext |

    Where-Object {
        $caminho = $_.FullName

        # Ignora pastas
        -not ($pastasIgnoradas | Where-Object {
            $caminho -like "*$_*"
        })
    } |

    Select-String -Pattern $listaStrings |

    ForEach-Object {

        [PSCustomObject]@{
            Texto      = $_.Pattern
            Arquivo    = $_.Path
            Linha      = $_.LineNumber
            Conteudo   = $_.Line.Trim()
        }
    }
}

# Remove duplicados
$resultados = $resultados | Sort-Object Texto,Arquivo,Linha -Unique

# ============================================
# EXPORTA RESULTADO
# ============================================
$resultados | ForEach-Object {

    "[$($_.Texto)] Arquivo: $($_.Arquivo) | Linha: $($_.Linha) | $($_.Conteudo)"

} | Out-File $arquivoSaida -Encoding utf8

# ============================================
# RESUMO NA TELA
# ============================================
Write-Host ""
Write-Host "=================================="
Write-Host "Pesquisa concluída"
Write-Host "Arquivo resultado: $arquivoSaida"
Write-Host "Total encontrado: $($resultados.Count)"
Write-Host "=================================="
