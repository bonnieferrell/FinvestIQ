"""FinvestIQ engine.

The engine is a package of domain modules, each a contiguous range of the
numbered sections listed below.  A module depends only on modules above it,
so the import graph is acyclic.

Modules:
    foundations             sections 1-3
    statements              sections 4-9
    valuation               sections 10-18
    statistics              sections 19-23
    simulation              sections 24-30
    backtesting             sections 31-33
    portfolio               sections 34-42
    risk                    sections 43-51
    market                  sections 52-60
    assistant               sections 61-68
    enterprise              sections 69-72
    credit_rates            sections 73-77
    wealth_alternatives     sections 78-89
    quant_extensions        sections 90-101
    research_extensions     sections 102-117
    specialised             sections 118-133
    operations              sections 134-150
    instruments             sections 151-172
    infrastructure          sections 173-184
    personal_finance        sections 185-190
    corporate_finance       sections 191-198
    tax_inclusive_finance   sections 199-205
    corporate_operations    sections 206-217
    niche_analytics         sections 218-222
    registry                section 223
    platform                section 224


The engine is the central computational library of the FinvestIQ platform.
It contains the financial intelligence engine, the quantitative
research engine, the portfolio optimization engine, the risk management
engine, market intelligence analytics, the AI financial research assistant
and the enterprise services that the HTTP API and background workers build
upon.

The package is organised in numbered sections.  Each section is
self-contained and depends only on sections that come before it, which
keeps the dependency graph acyclic and the code easy to navigate:

      1. Foundations: exceptions, constants and validation
      2. Numeric utilities and day-count conventions
      3. Time value of money
      4. Financial statement data model
      5. Horizontal and vertical analysis
      6. Financial ratio library
      7. Dupont analysis
      8. Cash flow analysis
      9. Earnings quality and distress models
     10. Cost of capital
     11. Discounted cash flow valuation
     12. Dividend discount models
     13. Comparable company valuation
     14. Enterprise value
     15. Free cash flow modelling
     16. Residual income and economic value added
     17. Fixed income analytics
     18. Option pricing
     19. Descriptive statistics and returns
     20. Probability distributions
     21. Statistical hypothesis testing
     22. Correlation and covariance modelling
     23. Volatility estimation
     24. Monte carlo and geometric brownian motion
     25. Advanced stochastic processes
     26. Regression analysis
     27. Arima modelling
     28. Garch modelling
     29. Time-series utilities and smoothing
     30. Scenario and sensitivity analysis
     31. Backtesting engine
     32. Strategy library
     33. Walk-forward optimisation
     34. Portfolio foundations
     35. Mean-variance optimisation
     36. Efficient frontier
     37. Alternative portfolio construction
     38. Black-litterman
     39. Asset allocation and rebalancing
     40. Performance metrics
     41. Performance attribution
     42. Benchmark comparison
     43. Value at risk and expected shortfall
     44. Var backtesting
     45. Drawdown analytics
     46. Stress testing
     47. Liquidity risk
     48. Market risk
     49. Concentration risk
     50. Exposure analysis
     51. Risk reporting
     52. Technical indicators: trend and momentum
     53. Technical indicators: volatility and volume
     54. Trend and regime detection
     55. Equity market analysis
     56. Foreign exchange analysis
     57. Cryptocurrency analysis
     58. Commodity analysis
     59. Market volatility monitoring
     60. Market data providers
     61. Financial natural language processing
     62. Financial metric extraction
     63. Earnings report summarisation
     64. Financial anomaly detection
     65. Company comparison
     66. Natural language financial queries
     67. Automated research reports
     68. Analytical explanations
     69. Access control
     70. Audit and notifications
     71. Report generation
     72. Workflow orchestration and caching
     73. Credit risk analytics
     74. Interest rate derivatives
     75. Fixed income portfolio management
     76. Factor investing research
     77. Machine learning forecasting
     78. Wealth and financial planning
     79. Private equity, LBO and venture valuation
     80. Real estate analytics
     81. Banking and financial institution metrics
     82. Esg and climate analytics
     83. Corporate finance decisions
     84. Execution analytics
     85. Corporate actions and price adjustment
     86. Financial planning and analysis
     87. Multi-currency valuation
     88. Watchlists and alert rules
     89. Data import, export and schema validation
     90. Copulas and dependence
     91. Volatility surface
     92. Macroeconomic analytics
     93. Index construction
     94. Screening engine
     95. Tax-loss harvesting
     96. Economic scenario generator
     97. Option strategy analytics
     98. Actuarial and annuity mathematics
     99. What-if analysis and pre-trade compliance
    100. Dashboard aggregation services
    101. Enterprise domain services
    102. Reference validation harness
    103. Market sentiment indicators
    104. Hedging and overlay strategies
    105. Statistical arbitrage research
    106. Changepoint and outlier detection in time series
    107. Earnings call analysis
    108. Three-statement forecasting
    109. Dividend and income analytics
    110. Model portfolio management
    111. Calculation lineage
    112. Localisation and formatting
    113. Report scheduling
    114. Bond relative value
    115. Sector reference data and peer statistics
    116. Advanced portfolio optimisation
    117. Data quality monitoring
    118. Exotic options
    119. Accounting schedules
    120. Decentralised finance analytics
    121. State-space models and bayesian estimation
    122. Treasury and cash management
    123. Manager selection and performance persistence
    124. Gips-style composite reporting
    125. Volatility trading
    126. Short-rate model calibration
    127. Utility-based portfolio choice
    128. Small business valuation and merger modelling
    129. Retirement income strategies
    130. Country risk
    131. Commentary generation
    132. Numerical methods
    133. Structured products
    134. Transaction ledger and p&l
    135. Suitability and investor protection
    136. Fund nav and fee calculations
    137. Market microstructure
    138. Commodity hedging programs
    139. Climate scenario analysis
    140. Regulatory filing text analysis
    141. Network analytics
    142. Digital advice workflow
    143. Nowcasting
    144. Fund liquidity stress testing
    145. Behavioural diagnostics
    146. Report packs
    147. Platform usage analytics
    148. Cohort and retention analytics
    149. Synthetic financial statements
    150. Custom metric expressions
    151. Insurance loss reserving
    152. Lending products
    153. Mortgage-backed securities
    154. Convertible and inflation-linked bonds
    155. Business day calendars
    156. Fund ratings
    157. Tax-aware asset location
    158. Simulation-based risk attribution
    159. Option-implied distributions
    160. Default probability term structure
    161. Private credit and project finance
    162. Corporate credit rating model
    163. Earnings estimates and consensus
    164. Valuation history
    165. Portfolio health check
    166. Defined benefit pension projection
    167. Venture portfolio simulation
    168. Next best analysis
    169. Position sizing
    170. Trade journal analytics
    171. Stress scenario discovery
    172. Tick aggregation
    173. Domain event bus
    174. Engine configuration and feature flags
    175. Correlation regimes
    176. Economic calendar events
    177. Entropy pooling
    178. Regulatory market risk
    179. Counterparty exposure
    180. Margin
    181. Hedge accounting effectiveness
    182. Loan portfolio vintage analysis
    183. Calendar anomalies
    184. Bond futures basis
    185. Transaction categorisation and personal budgeting
    186. Receivables, payables and expected credit loss
    187. Insurance needs analysis
    188. Education funding
    189. Estate planning projections
    190. Household lifetime cash-flow simulation
    191. Subscription revenue and cohort modelling
    192. Venture financing instruments and exit waterfalls
    193. Credit scorecard development
    194. Journal entry testing and forensic analytics
    195. Cost-volume-profit and pricing analytics
    196. Inventory planning
    197. Probabilistic customer lifetime value
    198. Debt refinancing and consolidation
    199. Progressive tax computation
    200. Activity-based costing and customer profitability
    201. Demand forecast evaluation
    202. Islamic finance instruments
    203. Microfinance portfolio metrics
    204. Rotating savings groups (chamas and roscas)
    205. Personal net worth and balance sheet
    206. Bank reconciliation
    207. Receivables finance and supply chain finance
    208. Aggregate loss models
    209. Fund fees and share class selection
    210. Pension decisions and payroll
    211. Project cost control and schedule risk
    212. Household cash management tools
    213. Seasonal agricultural finance
    214. Equity compensation planning
    215. Multi-unit retail and franchise economics
    216. Loan covenant forecasting
    217. Nonprofit fund accounting and grants
    218. Gig and self-employed income analysis
    219. Mobile money agent float management
    220. Energy investment appraisal
    221. Subscriber survival analysis
    222. Extended reference checks
    223. Operation registry
    224. Platform facade

All monetary quantities are plain floats in a single currency unless a
function documents otherwise.  Rates are decimals (0.05 means 5%).
Return series are simple (arithmetic) periodic returns unless noted.
"""

MODULES = (
    "foundations",
    "statements",
    "valuation",
    "statistics",
    "simulation",
    "backtesting",
    "portfolio",
    "risk",
    "market",
    "assistant",
    "enterprise",
    "credit_rates",
    "wealth_alternatives",
    "quant_extensions",
    "research_extensions",
    "specialised",
    "operations",
    "instruments",
    "infrastructure",
    "personal_finance",
    "corporate_finance",
    "tax_inclusive_finance",
    "corporate_operations",
    "niche_analytics",
    "registry",
    "platform",
)
