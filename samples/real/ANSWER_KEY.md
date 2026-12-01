# Answer key for the real FinQA test cases

Each source is a real 10-K page from the FinQA test split. Each answer mixes true claims,
deliberately altered claims and claims the page does not cover. Expected UI status:
Entailed = Supported, Contradicted = Contradicted, Neutral = Unsupported.

## ALXN annual report 2016, page 153 (FinQA)

Source: `ALXN_2016_page_153_source.txt` (paste) or `ALXN_2016_page_153_source.html` (upload)  
Answer: `ALXN_2016_page_153_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The borrowing under the term loan facility as a percentage of the total contractual maturities of long-term debt obligations due subsequent to december 31, 2016 is 114%. | Supported | nothing (true) |
| The portion of total outstanding term loan is due in the next 12 months as of december 31, 2016 is 5.7 bps. | Contradicted | unit_scale (pct_to_bps) |
| The total contractual maturities of long-term debt obligations due subsequent to december 31, 2018 are 3081. | Contradicted | period (year_in_evidence) |
| The total vesting date fair value of restricted stock awards which vested during 2007, 2006 and 2005 in $million was 74. | Unsupported | not in this page |
| The percentage change in total facility lease obligations from 2015 to 2016 is 2.3%. | Supported | nothing (true) |

## ECL annual report 2017, page 69 (FinQA)

Source: `ECL_2017_page_69_source.txt` (paste) or `ECL_2017_page_69_source.html` (upload)  
Answer: `ECL_2017_page_69_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percentage change in the total carrying amount of goodwill from 2016 to 2017 is 12.3%. | Supported | nothing (true) |
| The percent change in total acquisition integration and other expenses from 2006 to 2007 is 313%. | Unsupported | not in this page |
| The percentage change in the total carrying amount of goodwill from 2015 to 2017 is 10.4%. | Supported | nothing (true) |

## PM annual report 2017, page 32 (FinQA)

Source: `PM_2017_page_32_source.txt` (paste) or `PM_2017_page_32_source.html` (upload)  
Answer: `PM_2017_page_32_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The change in basis points of the rate of postretirement plans from 2016 to 2017 is -99.89. | Supported | nothing (true) |
| The percentage change in the pre-tax pension and postretirement expense from 2017 to 2018 is -17.6%. | Supported | nothing (true) |
| The total cost in millions of capital lease obligation, principal only is 2061. | Unsupported | not in this page |

## AMT annual report 2010, page 99 (FinQA)

Source: `AMT_2010_page_99_source.txt` (paste) or `AMT_2010_page_99_source.html` (upload)  
Answer: `AMT_2010_page_99_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percentage of outstanding amounts under the company 2019s long-term financing arrangements is current in 2010 is 1.34%. | Supported | nothing (true) |
| The percentage change in cash flows provided by (used in) operating activities including discontinued operations between 2009 and 2010 was -8%. | Unsupported | not in this page |

## MRO annual report 2004, page 125 (FinQA)

Source: `MRO_2004_page_125_source.txt` (paste) or `MRO_2004_page_125_source.html` (upload)  
Answer: `MRO_2004_page_125_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The 2004 rate of decrease in development costs was 11.3%. | Supported | nothing (true) |
| The average ending balance in the discounted ending cash flow balance was 5970. | Supported | nothing (true) |
| The percentage change in deferred tax assets and regulatory assets from 2013 to 2014 was 1.7%. | Unsupported | not in this page |

## BLL annual report 2010, page 37 (FinQA)

Source: `BLL_2010_page_37_source.txt` (paste) or `BLL_2010_page_37_source.html` (upload)  
Answer: `BLL_2010_page_37_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percentage decrease in cash flows from operations from 2009 to 2010 was 8.0%. | Supported | nothing (true) |
| The change in the net impairment from 2011 to 2012 was 13.4%. | Unsupported | not in this page |
| The percentage change in cash flows provided by (used in) operating activities including discontinued operations between 2009 and 2010 was -8 bps. | Contradicted | unit_scale (pct_to_bps) |
| The percentage change in cash flows provided by (used in) operating activities including discontinued operations between 2008 and 2009 was -11%. | Supported | nothing (true) |

## DVN annual report 2015, page 79 (FinQA)

Source: `DVN_2015_page_79_source.txt` (paste) or `DVN_2015_page_79_source.html` (upload)  
Answer: `DVN_2015_page_79_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percent of the change in the volatility factor was -5%. | Supported | nothing (true) |
| The total acres expiring in millions for other africa was 2983. | Unsupported | not in this page |
| The range of the 2014 grant-date fair value is 3.06. | Supported | nothing (true) |

## STT annual report 2014, page 54 (FinQA)

Source: `STT_2014_page_54_source.txt` (paste) or `STT_2014_page_54_source.html` (upload)  
Answer: `STT_2014_page_54_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percentage of outstanding amounts under the company 2019s long-term financing arrangements is current in 2010 is 1.34%. | Unsupported | not in this page |
| The roi of an investment in state street corporation from 20011 to 2012 is -11.4%. | Supported | nothing (true) |

## CDW annual report 2017, page 38 (FinQA)

Source: `CDW_2017_page_38_source.txt` (paste) or `CDW_2017_page_38_source.html` (upload)  
Answer: `CDW_2017_page_38_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The 2017 gross margin percent was 16.1%. | Supported | nothing (true) |
| The 2016 gross margin percent was 18%. | Supported | nothing (true) |
| The change in basis points of the rate of postretirement plans from 2016 to 2017 is -99.89. | Unsupported | not in this page |

## MSI annual report 2014, page 76 (FinQA)

Source: `MSI_2014_page_76_source.txt` (paste) or `MSI_2014_page_76_source.html` (upload)  
Answer: `MSI_2014_page_76_answer.txt`

| Claim | Expected | What was changed |
| --- | --- | --- |
| The percent change in expected volatility between 2013 and 2012 is -7.92%. | Contradicted | period (swap_years_order) |
| The percentage change in the weighted-average estimated fair value of employee stock options granted during from 2013 to 2014 was 12.16%. | Supported | nothing (true) |
| The percent change in number of shares purchased by employees between 2013 and 2014 is -6.7%. | Supported | nothing (true) |
| The total contractual maturities of long-term debt obligations due subsequent to december 31, 2016 are 3081. | Unsupported | not in this page |
