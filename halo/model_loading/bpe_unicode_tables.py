"""The two-stage Unicode 16.0.0 tables byte_level_bpe.c reads: per class set its Split regexes use ("qwen2"; "cased",
o200k's and Tekken's), a class per code point in the low bits and NFC_UNSAFE in bit 7; and the NFC check's, with its
composition data (byte_level_bpe.h, BPE_NFC_CHECK_*). stage1 holds a block index per 256 code points (4,352 B), stage2
its blocks of 256 B. Generated from the Unicode Character Database 16.0.0, zlib-compressed; checked on load."""

import base64
import functools
import hashlib
import zlib

STAGE1_LEN = 4352
# Per class set: its stage2 blocks and the SHA-256 of stage1 + stage2.
_SHAPES = {
    "qwen2": (140, "6f09af94b5ff3fb74305c59840873e82de5903dd913aff7baaec195494f4c4fe"),
    "cased": (145, "7995995aba78753e9cf85e538ea896a941395c9b374ff99db9c1b7d2d84e6894"),
}
_BLOBS_B64 = {
    "qwen2": (
        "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"
    ),
    "cased": (
        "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"
    ),
}


# The NFC check's table: per code point the rank of its canonical combining class (bits 0-5), MAYBE (bit 6:
# NFC_Quick_Check Maybe, composable) and FAIL (bit 7: NFC_Quick_Check No, a decomposition starting with a code point
# that is not Yes or with a non-starter, unassigned); then the primary composites' pairs whose second is MAYBE
# (first << 21 | second, uint64 LE, sorted) and, per starter whose decomposition holds non-starters, their highest
# rank (cp << 8 | rank, uint32 LE, sorted). Shape: stage2 blocks, pairs, starters, the SHA-256 of it all.
_NFC_CHECK_SHAPE = (148, 961, 992, "b697c2002238b76db8cce29fd3a44d30d66a0cf4141206576c584176fd86a3bc")
_NFC_CHECK_B64 = (
    "eNrtnQeAVMX9x+dYFjhuj+MElM7CUY5yyx0LiDULgr0X7Ligxo7KUS3J2BCNUVONmuT/TE+sifknRo1ZSTF2ERW7jyZK0cRuyD/5"
    "f3bfd/fq7u3e7Z3HcQ8/fN+U9/vNzJuZN292F40xBV18Xf3duvco7FkUKO5V0rvUmF369O236279B5iBgwabIUNN/BgWHD6ibOSo"
    "0WNMWx/lZuy48RMqQjlcMrFSR9oclVWTTHjylKm7T9tjz73M3vvs+6XI9Bn7zZy1/wEHHnTwIYcedvgRRx519DHHkvO42ccnrVWe"
    "EL/0xLqWTjLm5Mq0xynJcpw6p/K06Nw0pZkX/+v0MyqbOs40Xz4rFTi7XuI55tzzzr9g/oUXXbyg2piF8ahFi5csrVx2SeWll11e"
    "WfmVr9rKK668Ck9XX7PcXLsiY/u0q+O6+hHXf63RfDdkMvJ1Y25s0KCN5LupXvjmys6j8+g8Oo/Oo/PoPDqPzqPz6CDHN765c9ff"
    "7NzHtzrrv3Mf1fEjXO0d4XB1/E/15BDH5PPjf4fGjZvPce658fP58+P/hQo4psfD4XD4/vur779/SdgLhEIm8TcBTISnTJ0a/y9c"
    "+4j7tHGsd2Zt4szDNlZC29FvQapddoQjy7thm3HXvI4Q70fh+F8TQ16PSfTCUCJu4qRwzT5lSe/SXUwf07efCYdML6sjo/1ksq05"
    "Gr0ZHPGNzxyP3foP4KohQ6ur53tFjxe6fqZhbdel4p3KK0ZcTWOlaeTuBpuw7N2J+B2J/5cw7/0J27YZqbbOkXujhMIpQ6FMWU3N"
    "nJUKNfCX3j8tZOvOaNmU1ypbWDNqOMfqaazUmXF1x7xUOql6ZqjF885+9SP86iC17lJOc4q16WcOm1JZtdZnInWv86fcRmr7T1+K"
    "cOrhk5ofsvEvhz5b7zq/tbZW/zTpe2mdDmzrOGnSv0m69dW/zl/HfZr61y2Szb39a/mv3/5J25FIbS+Nmaxdwpr2T/pRtE2eeSkN"
    "6xGpe11N/SNZzBINUzI0f8P4Wu1fy3/iGD5PS5yG7Z9xWGTpv+79jzT0n2z+VGvWc5GuZWxOyy2/P3X/k/5TD9lItouBNC4zzBy1"
    "R0tNN7Z2VqpD1FpJRurX0mZsgOyPsjJ/natHcmR+UqU5akqbocYNk0aN8te0LBlGc9TrJTabMqR/fGWofIg/E+rekLR/1e94Y8rt"
    "2MSDsZzDmHIedX5T5zmUg72aAjXSglk2fy5Hqlv74r0/70eouRdq2jNttATLqckaO/JkprnGWu3FqNZj1eb4GpRt/uz82DzVo2UL"
    "9abWlxnHX4um5yxfT9vheMm6ffLzGtX4gz3z9Og3JmOGptYXeXj8ZlqW1F/ep+lPTflvzf7X1EKwkWOSyWN5sm5/2/gGCsfEcCj5"
    "jpPzuGvm/c/xfrWktRJbJXlobevPsBMRrrMDkU3/TEyptbbETKjmTT7kWczxaE6lfJE0I842uXXUgj2Hliy4fI3Obi24r76Gl7d4"
    "cOZaJmsbGdHx5i1Ido/436bAO2qtL8OJLmhad35royOc6lXo1PGhceFsjsmTJoUqwlNC6XZEc10fNMxv9afRl7nUn2a2v627E1Pv"
    "05P62y627t5irfzWtE0PsNnuBjR8g8txO5j+X1AQv8MFcUl2ds5DxCTGQ7PmP9sma8V2PR53/Kkib2umNP0nb8/XzqMVpp0daih1"
    "dptWWy6ETTMWPi3fX6vZ7a1z+JuabEyDZ3hu2tRK6IuYM7ObH22blGpnela1rL4VkyZPbPh9OdtaFZg5s+1aqv08U2wr94eO8gjt"
    "sMO2rW9wS2eVXJ+/eghn+fTJ//MpabFjzv+1P07O5Y0ku601f07759n1pXzU2t+otdR+WL5WPKFQKOtmyq56zau/L/2ds7nuJuR5"
    "vmnwTYv8L+BN4muMuo3x7+WZZix1/PVzNdTM6+8dc3/Hn7/x+0WtZvPZtLbzaPzLSLW/wuiFO2xrpeti3umuNsfe0h5e9nb4FUxL"
    "9lfyd4PqrB9CyY9cm/nOZOtMUrb9NPYOvgDO8ACvs75qOM4b6W0253tqm+i97XPCqLf1kftuaOsV2zZw1JrfZwi1m+dP/hq6nv1Q"
    "Htaj2b/NZFvecOq7Kvl4PWnsPaQ1v//yxTwNc/g9TZ7ztfR9PU1z2zQ3u968milbi8vTSvttDe1n7n+2OTNkHuefXBcCNjk353lb"
    "oelul4f51WY7VTX9c1JrWnX+b8bYbdYPb5OVCZma32c34T1cEKr7+WWaG9Uae845t5++qpr7I625D+YsOk6TbzKNT1Rtuv5og82U"
    "lnpqwati9nuOtb5Y27z9s+SLZNPTXAfdX8nD/rNNfGW10e2O5pYt2x39Jtc/If0QvrbBbNsjrG+htrw9c8if5/Hvz3pF6a/rvvnf"
    "6fbv18hiK4P3NOM3yw+EIrU9+22L1se+fLa/v47ZLAdYxv6RRZH8vrztoqec2kxr/Tx8XuHzp52/be3Hdva/f/c19vv3Or8/r1kt"
    "JX/vYcP1fqVR20H2q3Ab9+w5T/7UPZL4BwD0Iwmb9SMlP2M/Xd8LN9k/cvUWqX0WqemM6Z7PO/jzMU31U9f5fS1clOVl+mm8Pzfy"
    "+798+Y9XO/v1WDPrXz/Rn83ztIOtzzLegnZdvty2f+qsHWyGh2CkZn5N/iQtzfM8v/XPtSWS+f1NFKVla466YyOv98uft/e9nNaD"
    "HW/8pstff7+mWZ/T+NPtdzb384ymll/5vllZDPl0NdE13j8Fkrl9szafzOjvKP2z3Y6PdOk2pz6Q6WfJrVOfFs/fO8rHX+18/dPM"
    "SjX9/r3jHZ2zzA7VH9vAX8fq3x30yOf96aDjLZL6hyz1Lwv6O9qsl7/3p6aW7a0yG+T4eZy13r+F0vz6N/4jksb3czMtKNN+OaFj"
    "9p+I7aCrhh19WZXn8uZ9OslL/WqFu3TZkb7/1/qdq2PXLofu3/nqsdO8X+W46dfEDkwj30ZpZM+1832ofc4SX+j7ls30fcn4eUGr"
    "T007+euv7dBPt7zf/7b6PlnbtcfOvfrLuv7N/YcqvWPCBO8fIK2aED+SifpNZSj1v65p+s27RQO4le5/OBw2X+x6JlNFm5Oezw7W"
    "3ncMW/FTnrzYSf3PhhrYtfn5RylqLNT5AkzThmuVqPa/I9u5wm2V4dTZBh2/lRrdumrlaTOHRXKH3A9IfjO7wT8TVTvJZvt75Rav"
    "VMPt+vlX016NjDjPWucOU2vej3CL7l/dFXQWm1kdrP0mTw6FO/qGbxM9IFR/+2snGU82zX6v7WgLH71Tt+n7j/dI8JmGH6h0Pg9a"
    "pcHbTXk61udB6V7BTd0f5tnk23etz4NS/7eXmvypOGsafOxUy0iGqSj1gVKm9Jzr2/zb31b7pRnK1+T/6NDm6GHn2PnP3miz+0PG"
    "/rVTfn+n/X22menzx3ZQvNb+fK+xBW++CpXuCyXNv77pHa58rLDadv7O1P9sHpo/U3PVy9F+x79tuyHY8feVW6//7wzt1/m5Q3vr"
    "wZ3tkYcPVdr9en2HXP929s8dsUeZL/b9qPP974vtPzv7aJrms93jZ9N8jjSWUOML9ohLgbSL1CftKu0m7S7tIS2U9pQGpCXSUmmZ"
    "dJS0PGUvonRPq6QFvqjKE1W+qOx7OiYVbxVvZccq3dMKaZXU+BzZd2TfUX0d1ddRfR3Zd1RfR/V15M9RPR3V05F/R/4d1dNROTyt"
    "TNmNqRyuyuHKvyv/rvK58ufKbjK/KfTSPe0hDUjLpGOkISn3u1D3u1D3u1D3u1D3u1D3W/aDsu9poTQgLZGWSsuk5dLKlJ+I/EZ1"
    "fVT5oyqnp1XSAp9VPqt8Vvk8rZBWSbmfKq+j/I7qG1N6TPWMKV9M9mPKH5P9mOzHZD8mO67suKqPK3uu2s1Vu7my76rdXLWbp0XS"
    "gLREWiodJC2Tlqf8mp663z29cERhTwPSEmmptEw6Rlol5T701PiSnajsRHWdp6OlY1L5rPJZ5bPKZ5XP0wpplZRxJ7+O/Hrqk3aV"
    "dpP2kBZKe0qLpAFpibRUOkhaJh0pLZdWSCtT/mPKH1M5XZXTVTld1dtVuVzlT8abIo2/Io2vIo2vIo2vIo2vIo2vIo0rXedpobQs"
    "dX1E10eU39OAtExaJcVvQH4D8huQ34D8BjSuA/IfkP+A/Ac0jwc0vgMa3wGN74DKF9A8HtA4l72I0j2tktLPVJ6o8kVl39MxqXir"
    "eCs7VumeVkirpPQn2Xdk31F9HdXXUX0d2XdUX0f1deTPUT0d1dORf0f+HdXTUTk8rUzZjakcrsrhyr8r/67yufLnym4yvylWPypW"
    "PyrWPF6sebxY83ix5vFirx085b4X674X674X674X674X677LvqeF0oC0RFoqLZOWSytT9iO6LiK/UYWjui6q8kZVzqjyWeWzymeV"
    "z9MKaZWU+6p2cZTfUX1jSo+pnjHli8l+TPljsh+T/Zjsx2THlR1X9XJlz1W7uWo3V/ZdtZ+r9vO0SBqQlkhLpYOkZdLylF/TS/e9"
    "l8a7wp4GpCXSUmmZdIy0Ssp96KVxJjtR2YnqOk9HS8ek8tleXr2s8lvlt8pvld/TCmmVlHEo/478e+qTdpV2k/aQFkp7SoukAWmJ"
    "tFQ6SFomHSktl1ZIK1P+Y8ofUzldldNVOV3V31W5XJXH1XXJdFOicVmi8Vai8Vai8Vai8Vai8Vai+VXXeVoo7SktS9mJyE5E13ka"
    "kJZJq6TGZ/qp/yR0htT4Iv1lr79XHk8LpV19VumONKb4mMJuf9kZIDsDZGeA7CjeHeDlswM1rgd6+TwtTMU7A3X/B+q+KxxTuhkk"
    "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"
    "h+Bh+CM8An+C2KqC/wdWAPGF"
)


@functools.cache
def load_unicode_tables(classes: str) -> tuple[bytes, bytes, int]:
    """``(stage1, stage2, blocks)`` of the class set ``classes``; raises ValueError where the decompressed tables are
    not the ones generated."""
    blocks, sha256 = _SHAPES[classes]
    raw = zlib.decompress(base64.b64decode(_BLOBS_B64[classes]))
    if len(raw) != STAGE1_LEN + 256 * blocks or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"the {classes} Unicode class tables do not match their checksum")
    return raw[:STAGE1_LEN], raw[STAGE1_LEN:], blocks


@functools.cache
def load_nfc_check_table() -> tuple[bytes, bytes, int, bytes, int, bytes, int]:
    """``(stage1, stage2, blocks, pairs, pair count, starters, starter count)`` of the NFC check; raises ValueError where
    the decompressed table is not the one generated."""
    blocks, pairs, starters, sha256 = _NFC_CHECK_SHAPE
    raw = zlib.decompress(base64.b64decode(_NFC_CHECK_B64))
    stage2_end = STAGE1_LEN + 256 * blocks
    pairs_end = stage2_end + 8 * pairs
    if len(raw) != pairs_end + 4 * starters or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("the NFC check table does not match its checksum")
    return (
        raw[:STAGE1_LEN],
        raw[STAGE1_LEN:stage2_end],
        blocks,
        raw[stage2_end:pairs_end],
        pairs,
        raw[pairs_end:],
        starters,
    )
