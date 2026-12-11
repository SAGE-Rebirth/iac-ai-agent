data "aws_availability_zones" "available" {
  state = "available"
}

resource "aws_vpc" "data" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "orders-data" }
}

# No internet gateway or NAT: nothing in this network needs to reach the internet.
resource "aws_subnet" "private" {
  count = 2

  vpc_id            = aws_vpc.data.id
  cidr_block        = cidrsubnet(var.vpc_cidr, 8, count.index)
  availability_zone = data.aws_availability_zones.available.names[count.index]

  tags = { Name = "orders-data-${count.index}" }
}

# Take over the default group so nothing can use it by accident.
resource "aws_default_security_group" "data" {
  vpc_id = aws_vpc.data.id
}
