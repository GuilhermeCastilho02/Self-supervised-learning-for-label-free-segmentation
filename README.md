# Self-Supervised Learning para Segmentação *Label-Free* em Imagens de Raio-X Torácico

**Trabalho de Conclusão de Curso (Monografia)** — Bacharelado em Ciência de Dados e Inteligência Artificial  
**Instituição:** Escola de Matemática Aplicada – Fundação Getulio Vargas (FGV/EMAp)  
**Autor:** Guilherme Moreira Castilho  
**Orientador:** Prof. Dário Augusto Borges Oliveira  
**Ano:** 2026  

---

## Visão Geral

Este repositório reúne o código-fonte, os experimentos de ablação, os pesos treinados e o texto completo da monografia (`TCC - Guilherme Moreira Castilho.pdf`), que adapta e escala um pipeline de **aprendizado autossupervisionado (*label-free*)** — originalmente proposto por Ferreira et al. (2025) para ecocardiogramas — para a **segmentação automática dos campos pulmonares em radiografias de tórax**, sem o uso de máscaras anotadas manualmente durante o treinamento.

Para superar os desafios específicos das radiografias torácicas (sobreposição de costelas e estruturas mediastinais, baixo contraste tecidual, ausência de dinâmica temporal de vídeo e alterações patológicas como pneumonia e COVID-19), o pipeline combina:
1. **Heurísticas morfológicas de visão computacional** para extração inicial de *weak labels*;
2. **Filtro de Controle de Qualidade (*QC Score*)** baseado em funções de pertinência trapezoidais calibradas estatisticamente de forma *offline* e penalizações estruturais bilaterais;
3. **Treinamento progressivo em dois regimes** (*Early-Learning* + ciclos iterativos de *Self-Learning*) com arquitetura **U-Net (`ResNet-34`)** em resolução $256 \times 256$;
4. **Função de perda `WeightedDiceLoss`** (*Batch-Dice* agregada em lote e ponderada diretamente pelo *QC Score* de cada pseudomáscara).

---

## Estrutura do Repositório

```text
├── main.ipynb                          # Código limpo da versão final do pipeline label-free (treino completo)
├── avaliacao_externa.ipynb             # Código limpo da avaliação externa contra ground truth (COVID-QU-Ex)
├── ajuste_weak_labels_e_qc.ipynb       # Desenvolvimento das heurísticas de weak labels e evolução do QC Score
├── coleta_estatisticas_pulmoes.py      # Extração de 19 descritores morfométricos das máscaras de Shenzhen
├── estatisticas_completas.csv          # Base tabular gerada com as métricas morfométricas (Shenzhen)
├── estatisticas_mascaras.ipynb         # Análise exploratória e quantis (Q05–Q95) para calibração trapezoidal do QC
├── TCC - Guilherme Moreira Castilho.pdf # Texto completo da monografia (FGV/EMAp)
├── README.md
└── ablação_modelos_e_resultados/
    ├── validacao_externa_resultados.ipynb          # Notebook executado com resultados completos no COVID-QU-Ex
    ├── 20k_qc<limiar>_lr_<lr>_<variante>.ipynb     # Notebooks executados de cada experimento de ablação (8 versões) *
    ├── self_learning_unet 20k_qc<...>.pth          # Pesos intermediários após os ciclos de self-learning
    ├── final_unet 20k_qc<...>.pth                  # Pesos consolidados da U-Net Final
    └── history_loss 20k_qc<...>.json               # Histórico da função de perda por época e etapa
*As versões que são apenas "com_pesos" e sem_pesos" são com a `WeightedDiceLoss` e as versões "loss_antiga" são com a `DiceLoss` padrão.