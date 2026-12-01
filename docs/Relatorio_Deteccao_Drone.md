# Relatório do protótipo: IA em vídeo gravado de drone

**Data:** 1 de dezembro de 2026, 09:35 (horário de Brasília, America/Sao_Paulo)  
**Objetivo:** detectar e contar pessoas e veículos em ruas, com IDs anônimos. Sem reconhecimento facial e sem identificar ninguém.

## Fonte do vídeo e licença

- Arquivo: `/workspace/drone-ia/videos/pexels-5402007-london-street.mp4`
- Página: [Pexels 5402007](https://www.pexels.com/video/drone-footage-of-people-walking-at-the-sidewalks-5402007/)
- Autor: George Morina
- Licença: [Pexels License](https://www.pexels.com/license/) (uso gratuito pessoal e comercial; atribuição não é obrigatória, mas é registrada aqui)
- Conteúdo: passagem baixa/oblíqua pela Regent Street, em Londres, com pedestres na calçada, carros e lojas. Duração 26,41 s, 1920×1080, 29,97 fps.
- Este clipe é filmagem urbana elevada (título no Pexels: *drone footage*), não uma vista nadir de alta altitude.

Detalhes em `/workspace/drone-ia/videos/FONTES_E_LICENCAS.txt`.

## Modelo e processamento

- Modelo: **YOLO11n** (`yolo11n.pt`, Ultralytics 8.4.224), pesos pré-treinados no COCO
- Rastreador: **ByteTrack** (`bytetrack.yaml`)
- Confiança mínima: 0,30 · tamanho de inferência: 640 px · dispositivo: **CPU** (sem GPU)
- Trecho processado: **791 quadros**, 26,393 s (o clipe inteiro, abaixo do limite de 40 s)
- Tempo medido: **31,08 s** no total · **25,45 fps** de processamento em média
- Saída: `/workspace/drone-ia/output/video_anotado.mp4` (1920×1080, 29,97 fps, 791 quadros, ~26,9 MB, H.264)
- Rótulos em português na base da caixa (não sobre o rosto). IDs apenas numéricos.

Script: `/workspace/drone-ia/scripts/detect_track.py`

## Resultados medidos

Contagens do rastreador. Os **picos e as médias por quadro** são os números mais confiáveis. Os **IDs únicos inflacionam** quando uma trilha quebra (ver limitações).

| Classe       | Pico no mesmo quadro | Média por quadro | IDs únicos do ByteTrack | Detecções (soma das caixas) |
|--------------|----------------------:|-----------------:|------------------------:|----------------------------:|
| Pessoas      | 14 (quadro 214)      | 9,51             | 144                     | 7.524                       |
| Carros       | 5 (quadro 520)       | 0,80             | 24                      | 630                         |
| Motos        | 0                    | 0,00             | 0                       | 0                           |
| Bicicletas   | 1 (quadro 230)       | 0,01             | 3                       | 8                           |
| Ônibus       | 1 (quadro 452)       | 0,01             | 4                       | 11                          |
| Caminhões    | 1 (quadro 725)       | 0,01             | 2                       | 7                           |

Altura das caixas de pessoa (só o que foi medido): mínima 65 px, mediana 158 px, máxima 287 px, em 1.080 px de altura de quadro.

Conferência visual de amostras (quadros 0, 197, 214/pico de pessoas, 230, 395, 452, 520, 593, 725 e 783):

- O pico de **14 pessoas** no quadro 214 é compatível com o que se vê na calçada naquele instante (cerca de uma dezena e meia de pedestres visíveis, com alguma sobreposição).
- Carros no quadro 520: há de fato vários veículos no corredor da rua, mais um táxi/carro em primeiro plano; o pico de 5 é plausível.
- **IDs únicos de pessoa (144) não são um censo de indivíduos.** Nos mesmos trechos em que a calçada tem ~10–14 pessoas, os IDs já passam de 80 por volta de 7 s, 200 no meio do clipe e 600 no final. O pan, a oclusão pelos semáforos e o agrupamento na calçada quebram trilhas e geram IDs novos.
- Falso positivo de classe: no quadro 230, um pedestre a pé foi marcado como **bicicleta** (confiança 0,50). As 3 “bicicletas únicas” não são confiáveis.
- Falso positivo de classe: no quadro 725, a traseira de um **táxi preto** foi marcada como **caminhão** (confiança 0,50).
- No quadro 452, um veículo escuro ao fundo foi marcado como **ônibus** (confiança 0,45); não dá para afirmar que seja um ônibus. Um ônibus vermelho aparece mais adiante no clipe e, em vários quadros, não recebeu caixa.
- Manequim: no quadro 783, um manequim na vitrine da Tory Burch foi marcado como pessoa (ID 676, confiança 0,54). Em outros quadros, manequins da Longchamp e da vitrine vizinha não foram marcados.
- Pedestres muito pequenos no fundo da rua (à esquerda no início, ao fundo da Regent Street depois do pan) em geral **não** foram detectados.
- Pessoas atrás dos postes de semáforo às vezes somem ou trocam de ID. A figura muito desfocada de colete amarelo no final foi marcada só como pessoa; se havia bicicleta ou moto, o veículo não foi detectado.
- Motos: **0** no clipe processado. Não inventei presença de moto.

JSON completo: `/workspace/drone-ia/output/metricas.json`.

## Limitações

1. O modelo é o COCO genérico (YOLO11n), não foi treinado em vista aérea nadir. Neste ângulo baixo ele funciona de forma útil para pessoas próximas; em voo alto, pessoas viram poucos pixels e o desempenho cairia — aí faria sentido afinar com VisDrone ou conjunto semelhante.
2. ByteTrack, neste clipe com pan e oclusão, **não sustenta IDs estáveis**. Use o pico/média no quadro para ocupar a rua; não use a soma de IDs como número de pessoas distintas.
3. Há confusão entre classes de veículo (táxi×caminhão, van×ônibus) e pelo menos um pedestre classificado como bicicleta, além de manequim em vitrine.
4. Não há reconhecimento facial nem tentativa de dizer quem é a pessoa. Mesmo assim, neste ângulo baixo alguns rostos aparecem no vídeo original; o protótipo só desenha a caixa do corpo, com o rótulo na base.
5. Processamento medido nesta máquina, em CPU de 8 núcleos, a 25,45 fps — perto de tempo real para este modelo e resolução de inferência. Em um computador mais fraco, ou com modelo maior, o fps cai.

## Como rodar com a câmera de um drone real

O mesmo script aceita arquivo, webcam ou fluxo ao vivo: `--source rtsp://IP:porta/stream` ou `--source 0` se o controle (HDMI/USB) aparecer como câmera no computador. Em drones com computador de bordo (por exemplo NVIDIA Jetson Nano/Orin), instala-se o mesmo ambiente e roda-se com `--device 0` para usar a GPU e chegar em tempo real; em DJI, a via mais simples no começo é receber o vídeo no solo (SDK, RTMP/RTSP ou saída do controle) e processar no notebook. Voo no Brasil precisa seguir ANAC e DECEA; a detecção deve permanecer anônima (caixas e IDs), sem reconhecimento facial, e filmagem de rua exige cuidado com a LGPD.
