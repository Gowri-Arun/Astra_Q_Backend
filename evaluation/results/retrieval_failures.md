# Retrieval Failure Analysis

Total retrieval failures: 17

## Failure Category Summary

| Category | Count |
|----------|-------|
| ranking_failure | 17 |

## Detailed Failures

### q009: `Which products does INSAT-3D provide?`
- **Category:** satellite
- **Difficulty:** easy
- **Expected sources:** ['INSAT3D_Products.pdf', 'INSAT-3DS_Operational_Products_V1.pdf']
- **Normalized expected:** ['insat3d_products.pdf', 'insat-3ds_operational_products_v1.pdf']
- **Top 5 retrieved:** ['Incremental-ATBD-12Feb2020.pdf', 'Incremental-ATBD-12Feb2020.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf']
- **Failure category:** ranking_failure

### q010: `Which satellites observe rainfall?`
- **Category:** parameter
- **Difficulty:** medium
- **Expected sources:** ['HEM_rain-revised-atbd.pdf', 'ATBD-for-saphir-rain-ver2.pdf']
- **Normalized expected:** ['hem_rain-revised-atbd.pdf', 'atbd-for-saphir-rain-ver2.pdf']
- **Top 5 retrieved:** ['INSAT_3D_ATBD_MAY_2015.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf', 'MT_ATBD_ver3_Final2.pdf']
- **Failure category:** ranking_failure

### q013: `Tell me about ocean color products from MOSDAC.`
- **Category:** product
- **Difficulty:** medium
- **Expected sources:** ['ATBD_AnalysedCHL_GlobalOcean.pdf', 'OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf']
- **Normalized expected:** ['atbd_analysedchl_globalocean.pdf', 'ocm_analysedchl_globalocean_atvdv1.0.1.pdf']
- **Top 5 retrieved:** ['mosdac-data-guidelines_english.pdf', 'OCM_IOPS_ATBD.pdf', 'OCM_IOPS_ATBD.pdf']
- **Failure category:** ranking_failure

### q016: `Which satellites carry imaging radiometers?`
- **Category:** payload
- **Difficulty:** medium
- **Expected sources:** ['INSAT_3D_ATBD_MAY_2015.pdf']
- **Normalized expected:** ['insat_3d_atbd_may_2015.pdf']
- **Top 5 retrieved:** ['OCM_AOD_ATBD V1_1.pdf', 'OCM_AOD_ATBD V1_1.pdf', 'MT_ATBD_ver3_Final2.pdf']
- **Failure category:** ranking_failure

### q017: `What parameters does the INSAT-3D sounder measure?`
- **Category:** parameter
- **Difficulty:** medium
- **Expected sources:** ['INSAT3D_Products.pdf', 'INSAT-3DS_Operational_Products_V1.pdf']
- **Normalized expected:** ['insat3d_products.pdf', 'insat-3ds_operational_products_v1.pdf']
- **Top 5 retrieved:** ['ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'Incremental-ATBD-12Feb2020.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf']
- **Failure category:** ranking_failure

### q019: `What regions does INSAT-3D cover?`
- **Category:** satellite
- **Difficulty:** easy
- **Expected sources:** ['INSAT3D_Products.pdf']
- **Normalized expected:** ['insat3d_products.pdf']
- **Top 5 retrieved:** ['ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'Incremental-ATBD-12Feb2020.pdf', 'Incremental-ATBD-12Feb2020.pdf']
- **Failure category:** ranking_failure

### q021: `What is the swath width of Oceansat-2 OCM?`
- **Category:** product
- **Difficulty:** hard
- **Expected sources:** ['OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf']
- **Normalized expected:** ['ocm_analysedchl_globalocean_atvdv1.0.1.pdf']
- **Top 5 retrieved:** ['OCM_FLH_ATBD.pdf', 'OCM_AOD_ATBD V1_1.pdf', 'OCM_FLH_ATBD.pdf']
- **Failure category:** ranking_failure

### q022: `Which products use the ATBD algorithm?`
- **Category:** algorithm
- **Difficulty:** medium
- **Expected sources:** ['ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'HEM_rain-revised-atbd.pdf']
- **Normalized expected:** ['atbd_insat-3d_sst_rev_v1.1.pdf', 'hem_rain-revised-atbd.pdf']
- **Top 5 retrieved:** ['Incremental-ATBD-12Feb2020.pdf', 'Incremental-ATBD-12Feb2020.pdf', 'Incremental-ATBD-12Feb2020.pdf']
- **Failure category:** ranking_failure

### q023: `Compare INSAT-3D and INSAT-3DR capabilities.`
- **Category:** satellite
- **Difficulty:** hard
- **Expected sources:** ['INSAT3D_Products.pdf', 'INSAT-3DS_Operational_Products_V1.pdf']
- **Normalized expected:** ['insat3d_products.pdf', 'insat-3ds_operational_products_v1.pdf']
- **Top 5 retrieved:** ['Incremental-ATBD-12Feb2020.pdf', 'ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'Incremental-ATBD-12Feb2020.pdf']
- **Failure category:** ranking_failure

### q036: `Tell me about Oceansat-3 and its rainfall products.`
- **Category:** cross_document
- **Difficulty:** hard
- **Expected sources:** ['ATBD_AnalysedCHL_GlobalOcean.pdf']
- **Normalized expected:** ['atbd_analysedchl_globalocean.pdf']
- **Top 5 retrieved:** ['SCAT_Upwelling_Index_ATBD.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf']
- **Failure category:** ranking_failure

### q048: `Describe the Kalpana-1 mission objectives.`
- **Category:** satellite
- **Difficulty:** medium
- **Expected sources:** ['INSAT_3D_ATBD_MAY_2015.pdf']
- **Normalized expected:** ['insat_3d_atbd_may_2015.pdf']
- **Top 5 retrieved:** ['SALP-MU-M-OP-15984-CN_0102[1]_handbook.pdf', 'SALP-MU-M-OP-15984-CN_0102[1]_handbook.pdf', 'INSAT3D_Products.pdf']
- **Failure category:** ranking_failure

### q049: `What are the products related to ocean temperature?`
- **Category:** product
- **Difficulty:** medium
- **Expected sources:** ['ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'ATBD_SCAT_v1_fuldoc2.pdf']
- **Normalized expected:** ['atbd_insat-3d_sst_rev_v1.1.pdf', 'atbd_scat_v1_fuldoc2.pdf']
- **Top 5 retrieved:** ['OCM_IOPS_ATBD.pdf', 'OCM_POC_ATBD.pdf', 'OCM_IOPS_ATBD.pdf']
- **Failure category:** ranking_failure

### q051: `What is the difference between Rainfall and Precipitation products?`
- **Category:** parameter
- **Difficulty:** medium
- **Expected sources:** ['HEM_rain-revised-atbd.pdf', 'ATBD-for-saphir-rain-ver2.pdf']
- **Normalized expected:** ['hem_rain-revised-atbd.pdf', 'atbd-for-saphir-rain-ver2.pdf']
- **Top 5 retrieved:** ['INSAT_3D_ATBD_MAY_2015.pdf', 'MT_ATBD_ver3_Final2.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf']
- **Failure category:** ranking_failure

### q054: `What is the role of GSAT-31 in data relay?`
- **Category:** satellite
- **Difficulty:** medium
- **Expected sources:** ['INSAT_3D_ATBD_MAY_2015.pdf']
- **Normalized expected:** ['insat_3d_atbd_may_2015.pdf']
- **Top 5 retrieved:** ['ATBD_SCAT_v1_fuldoc2.pdf', 'scatsat_level4_dataproducts.pdf', 'Incremental-ATBD-12Feb2020.pdf']
- **Failure category:** ranking_failure

### q055: `How does atmospheric correction work for ocean color?`
- **Category:** algorithm
- **Difficulty:** hard
- **Expected sources:** ['OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf', 'ATBD_AnalysedCHL_GlobalOcean.pdf']
- **Normalized expected:** ['ocm_analysedchl_globalocean_atvdv1.0.1.pdf', 'atbd_analysedchl_globalocean.pdf']
- **Top 5 retrieved:** ['OCM_POC_ATBD.pdf', 'OCM_IOPS_ATBD.pdf', 'OCM_AOD_ATBD V1_1.pdf']
- **Failure category:** ranking_failure

### q057: `Describe the cloud detection algorithm used in Oceansat-2.`
- **Category:** algorithm
- **Difficulty:** hard
- **Expected sources:** ['ATBD_AnalysedCHL_GlobalOcean.pdf', 'OCM_AnalysedCHL_GlobalOcean_ATVDv1.0.1.pdf']
- **Normalized expected:** ['atbd_analysedchl_globalocean.pdf', 'ocm_analysedchl_globalocean_atvdv1.0.1.pdf']
- **Top 5 retrieved:** ['ATBD_INSAT-3D_SST_REV_V1.1.pdf', 'INSAT_3D_ATBD_MAY_2015.pdf', 'ATBD_INSAT-3D_SST_REV_V1.1.pdf']
- **Failure category:** ranking_failure

### q059: `How many products does the knowledge graph contain for INSAT-3D?`
- **Category:** direct_factual
- **Difficulty:** easy
- **Expected sources:** ['INSAT3D_Products.pdf']
- **Normalized expected:** ['insat3d_products.pdf']
- **Top 5 retrieved:** ['INSAT_3D_ATBD_MAY_2015.pdf', 'Incremental-ATBD-12Feb2020.pdf', 'Incremental-ATBD-12Feb2020.pdf']
- **Failure category:** ranking_failure
